"""Process-local vLLM 0.28 scheduler probe. All allocation decisions remain in vLLM."""
import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler


class PressureScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = Path(os.environ["PRESSURE_ENGINE_EVENTS"]).open("x", buffering=1)
        self.allocating = None
        self.denied = set()
        self.last_failure = None
        self.last_sample = 0.
        manager = self.kv_cache_manager
        pool = manager.block_pool
        self.record("capacity", hybrid_kv_enabled=not self.scheduler_config.disable_hybrid_kv_cache_manager,
                    total_blocks=pool.num_gpu_blocks, free=pool.get_num_free_blocks())
        allocate = manager.allocate_slots
        free = manager.free
        evict = pool._maybe_evict_cached_block
        estimate = manager.coordinator.get_num_blocks_to_allocate

        def observed_estimate(*args, **kwargs):
            count = estimate(*args, **kwargs)
            self.last_estimate = count
            return count

        def observed_allocate(request, *args, **kwargs):
            rid = request.request_id
            self.allocating = rid
            self.last_estimate = None
            try:
                result = allocate(request, *args, **kwargs)
            finally:
                self.allocating = None
            if result is None:
                self.last_failure = rid
                if rid not in self.denied:
                    self.denied.add(rid)
                    self.record("kv_denied", rid, status=request.status.name,
                                requested_blocks=self.last_estimate, free=pool.get_num_free_blocks(),
                                reserved=kwargs.get("reserved_blocks", 0), watermark=manager.watermark_blocks)
            elif rid in self.denied or request.status.name != "RUNNING":
                self.denied.discard(rid)
                self.record("allocated", rid, status=request.status.name,
                            local_hit=kwargs.get("num_new_computed_tokens", 0),
                            external_hit=kwargs.get("num_external_computed_tokens", 0),
                            free=pool.get_num_free_blocks())
            return result

        def observed_free(request):
            blocks = [b for group in manager.get_blocks(request.request_id).blocks for b in group if not b.is_null]
            free(request)
            # Hash distinguishes a released prefix from later reuses of the same physical slot.
            self.record("release", request.request_id, status=request.status.name,
                        blocks=[[b.block_id, b.block_hash.hex(), b.ref_cnt] for b in blocks if b.block_hash])
            self.denied.discard(request.request_id)

        def observed_evict(block):
            old = block.block_hash
            removed = evict(block)
            if removed:
                self.record("evicted", self.allocating, block=block.block_id, old_hash=old.hex() if old else None)
            return removed

        manager.coordinator.get_num_blocks_to_allocate = observed_estimate
        manager.allocate_slots = observed_allocate
        manager.free = observed_free
        pool._maybe_evict_cached_block = observed_evict

    def record(self, event, request_id=None, **fields):
        self.events.write(json.dumps(dict(ns=time.time_ns(), event=event, request_id=request_id, **fields)) + "\n")

    def schedule(self, *args, **kwargs):
        self.last_failure = None
        result = super().schedule(*args, **kwargs)
        now = time.monotonic()
        if now - self.last_sample >= 1:
            self.last_sample = now
            self.record("sample", free=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                        running=len(self.running), waiting=len(self.waiting), skipped=len(self.skipped_waiting))
        return result

    def _preempt_request(self, request, *args, **kwargs):
        self.record("preempted", request.request_id, allocator_request=self.last_failure,
                    output_tokens=request.num_output_tokens)
        return super()._preempt_request(request, *args, **kwargs)
