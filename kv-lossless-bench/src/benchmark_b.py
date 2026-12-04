"""Experiment B: matched eager/graph inference and standalone KV codec costs.

B1: full prefill KV encoding / prefill. B2: past KV decoding / fixed-T step.
B3: newly generated 64-token KV encoding / one 64-step decode window.
These are isolated cost ratios, not integrated serving slowdowns.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from run_metadata import new_metadata
from zipserv_encoder import allocate as allocate_encoder, encode_out, extension
from zipserv_decoder import DecoderInput, allocate as allocate_decoder, decode_out

ROOT = Path(__file__).resolve().parents[1]
MODEL = "/lustre/hybyun0207/models/Llama-3.1-8B-Instruct"


def region(scenario, context):
    if scenario not in ("b1", "b2", "b3") or context < 64 or context % 64:
        raise ValueError("Scenario must be b1/b2/b3; context a positive multiple of 64")
    return (context, context + 64) if scenario == "b3" else (0, context)


def build_sequence(stream, bos, context):
    needed = context - len(bos)
    if needed < 1 or len(stream) < needed:
        raise ValueError("Insufficient evaluation tokens")
    return bos + stream[:needed]


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    if not v.size or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("Expected finite, nonnegative timing samples")
    return dict(n=int(v.size), mean=float(v.mean()), p50=float(np.median(v)),
                p95=float(np.percentile(v, 95)), min=float(v.min()), max=float(v.max()),
                std=float(v.std(ddof=1)) if v.size > 1 else 0.0)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def cache_tensors(cache):
    # Transformers 4.57 StaticCache: direct layer access avoids legacy tuple APIs.
    return [(layer.keys, layer.values) for layer in cache.layers]


class Inference:
    """Static storage, explicit positions, no CPU reads of CUDA positions.

    Future cache slots can contain stale data after reset. The explicit causal
    mask excludes them. Past [0:T] slots are never modified by decode steps.
    """
    def __init__(self, model, ids, scenario):
        from transformers import StaticCache
        self.model, self.ids, self.scenario = model, ids, scenario
        self.context = ids.shape[1]
        self.steps = 64 if scenario == "b3" else 1
        self.capacity = self.context if scenario == "b1" else self.context + self.steps
        self.cache = StaticCache(config=model.config, max_cache_len=self.capacity)
        self.prefill_pos = torch.arange(self.context, device=ids.device)
        self.output = None
        self.prefill()
        self.first = self.output.logits[:, -1].argmax(-1, keepdim=True).clone()
        self.token = self.first.clone()
        self.pos = torch.tensor([self.context], device=ids.device)
        self.key_positions = torch.arange(self.capacity, device=ids.device)
        self.generated = torch.empty((1, self.steps), dtype=torch.long, device=ids.device)

    def prefill(self):
        self.output = self.model(input_ids=self.ids, past_key_values=self.cache,
                                 cache_position=self.prefill_pos,
                                 position_ids=self.prefill_pos.unsqueeze(0),
                                 use_cache=True, logits_to_keep=1)

    def reset(self):
        if self.scenario != "b1":
            self.token.copy_(self.first)
            self.pos.fill_(self.context)

    def run(self):
        if self.scenario == "b1":
            self.prefill()
            return
        for i in range(self.steps):
            # Boolean SDPA mask: True means the key can be attended to.
            mask = (self.key_positions <= self.pos).view(1, 1, 1, self.capacity)
            out = self.model(input_ids=self.token, past_key_values=self.cache,
                             cache_position=self.pos, position_ids=self.pos.unsqueeze(0),
                             attention_mask=mask, use_cache=True, logits_to_keep=1)
            self.token.copy_(out.logits[:, -1].argmax(-1, keepdim=True))
            self.generated[:, i:i+1].copy_(self.token)
            self.pos.add_(1)

    def sources(self, begin, end):
        return [tensor[:, :, begin:end, :] for pair in cache_tensors(self.cache) for tensor in pair]

    def snapshot(self):
        end = self.context if self.scenario == "b1" else self.capacity
        # All layers/heads; also compare future/new slots to catch incorrect graph positions.
        kv = [t.view(torch.uint16).cpu().clone() for t in self.sources(0, end)]
        tokens = (self.output.logits[:, -1].argmax(-1, keepdim=True)
                  if self.scenario == "b1" else self.generated).cpu().clone()
        return tokens, kv


def capture(run, reset=lambda: None):
    # Warm up on a side stream. Each warm-up runs from the same reset state.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            reset()
            run()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    reset()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    reset()
    torch.cuda.synchronize()
    return graph


def verify_inference_graph(state, graph):
    graph_output = state.output
    state.reset()
    state.run()
    expected_tokens, expected_kv = state.snapshot()
    state.reset()
    state.output = graph_output
    graph.replay()
    actual_tokens, actual_kv = state.snapshot()
    if not torch.equal(expected_tokens, actual_tokens):
        raise RuntimeError("Graph generated tokens differ from eager")
    for i, (a, b) in enumerate(zip(expected_kv, actual_kv)):
        if not torch.equal(a, b):
            raise RuntimeError(f"Graph KV bits differ from eager: layer {i // 2} {'KV'[i % 2]}")
    if state.scenario != "b1" and state.pos.item() != state.capacity:
        raise RuntimeError("Graph did not advance positions through the complete window")
    state.reset()


class Codec:
    def __init__(self, sources, starts, scenario):
        self.sources = sources
        self.matrices = [torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in sources]
        self.scenario = scenario
        self.starts = starts
        self.layout()
        self.encoded, self.inputs, self.outputs = [], [], []
        self.original_bytes = sum(t.numel() * t.element_size() for t in self.matrices)
        self.stored_bytes = 0
        for i, tensor in enumerate(self.matrices):
            matrix = tensor.view(-1, tensor.shape[-1])
            encoded = allocate_encoder(matrix)
            encode_out(matrix, starts[i], encoded)
            # Read only payload lengths; no whole payload CPU transfers are needed.
            g = matrix.numel() // 4096
            high, full = map(int, encoded.buffers[9].view(-1, 2)[-1].cpu().tolist())
            sizes = [g*64, g*64, g*64, high, full, g*8, (g+1)*2]
            persistent = DecoderInput.from_encoder(encoded)
            self.stored_bytes += sum(n * a.element_size() for n, a in zip(sizes, persistent.arrays))
            output = allocate_decoder(persistent)
            decode_out(persistent, output)
            if not torch.equal(output.view(torch.uint16), matrix.view(torch.uint16)):
                raise RuntimeError(f"Codec round trip failed: layer {i // 2} {'KV'[i % 2]}")
            if scenario == "b2":
                # Decoder holds only compact persistent arrays, no encoder workspace.
                compact = DecoderInput(persistent.shape, persistent.start,
                                       [a[:n].clone() for a, n in zip(persistent.arrays, sizes)])
                self.inputs.append(compact)
                self.outputs.append(output)
            else:
                self.encoded.append(encoded)
        self.allocated_codec_bytes = (
            sum(b.allocated_bytes for b in self.encoded)
            + sum(a.numel() * a.element_size() for b in self.inputs for a in b.arrays)
            + sum(a.numel() * a.element_size() for a in self.outputs))

    def layout(self):
        # Explicit preallocated copies; no reshape of a strided view that could allocate.
        for source, destination in zip(self.sources, self.matrices):
            destination.copy_(source)

    def run(self):
        if self.scenario == "b2":
            for encoded, output in zip(self.inputs, self.outputs):
                decode_out(encoded, output)
        else:
            for tensor, start, encoded in zip(self.matrices, self.starts, self.encoded):
                encode_out(tensor.view(-1, tensor.shape[-1]), start, encoded)

    def verify(self):
        for i, tensor in enumerate(self.matrices):
            encoded = self.inputs[i] if self.scenario == "b2" else self.encoded[i]
            output = self.outputs[i] if self.scenario == "b2" else allocate_decoder(encoded)
            decode_out(encoded, output)
            if not torch.equal(output.view(torch.uint16), tensor.view(-1, tensor.shape[-1]).view(torch.uint16)):
                raise RuntimeError(f"Codec verification failed: layer {i // 2} {'KV'[i % 2]}")


def measure(run, reset, warmup, repeats, series):
    """GPU and wall use separate samples; reset/sync is outside each timed unit."""
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        reset()
        run()
    stream.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()  # Initialize CUDA events outside measurement.
    values = []
    for _ in range(repeats):
        reset()
        stream.synchronize()
        if series == "gpu_event_span":
            start.record()
            run()
            end.record()
            end.synchronize()
            values.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter_ns()
            run()
            stream.synchronize()
            values.append((time.perf_counter_ns() - t0) / 1e6)
    return values


def compare_rows(samples, scenario, context, mode, trials, warmup, repeats, codec, capacity):
    rows = []
    for series in ("gpu_event_span", "wall_sync"):
        inference = stats(samples[(mode, "inference", series)])
        coding = stats(samples[(mode, "codec", series)])
        layout = stats(samples[(mode, "layout", series)])
        row = dict(scenario=scenario, context=context, batch=1, mode=mode, series=series,
                   kv_token_begin=region(scenario, context)[0], kv_token_end=region(scenario, context)[1],
                   codec_round_trip_verified=True, graph_matches_eager=True if mode == "graph" else "",
                   cache_capacity=capacity, decode_steps=64 if scenario == "b3" else (1 if scenario == "b2" else 0),
                   warmup=warmup, repeats_per_trial=repeats, trials=trials,
                   original_kv_bytes=codec.original_bytes, stored_kv_bytes=codec.stored_bytes,
                   kv_saving=1-codec.stored_bytes/codec.original_bytes,
                   codec_allocated_bytes=codec.allocated_codec_bytes,
                   codec_to_inference_ratio=coding["p50"] / inference["p50"],
                   codec_per_decode_step_ms=coding["p50"] / 64 if scenario == "b3" else "")
        for component, summary in (("inference", inference), ("codec", coding), ("layout", layout)):
            row.update({f"{component}_{key}": value for key, value in summary.items()})
        rows.append(row)
    return rows


def run_case(model, ids, starts, args):
    state = Inference(model, ids, args.scenario)
    state.reset()
    state.run()  # B3 must generate the actual 64 new KV tokens before staging.
    begin, end = region(args.scenario, args.context)
    codec = Codec(state.sources(begin, end), starts, args.scenario)
    torch.cuda.synchronize()
    runners = {"eager": {"inference": state.run, "codec": codec.run, "layout": codec.layout}}
    graphs, failures = [], []
    if "graph" in args.modes:
        try:
            inference_graph = capture(state.run, state.reset)
            verify_inference_graph(state, inference_graph)
            codec_graph = capture(codec.run)
            codec_graph.replay()
            codec.verify()
            layout_graph = capture(codec.layout)
            layout_graph.replay()
            codec.run()
            codec.verify()
            graphs = [inference_graph, codec_graph, layout_graph]
            runners["graph"] = dict(zip(("inference", "codec", "layout"), (g.replay for g in graphs)))
        except (RuntimeError, ValueError) as error:
            if torch.cuda.is_current_stream_capturing():
                raise
            torch.cuda.synchronize()
            failures.append(dict(scenario=args.scenario, context=args.context, mode="graph", reason=str(error)))
            print(f"Graph unavailable: {error}", flush=True)
    runners = {mode: runners[mode] for mode in args.modes if mode in runners}
    if not runners:
        raise RuntimeError("No requested execution mode is available")
    samples = {(m, c, s): [] for m in runners for c in ("inference", "codec", "layout")
               for s in ("gpu_event_span", "wall_sync")}
    rng = random.Random(args.seed)
    raw = []
    for trial in range(args.trials):
        groups = list(samples)
        rng.shuffle(groups)
        for mode, component, series in groups:
            reset = state.reset if component == "inference" else (lambda: None)
            values = measure(runners[mode][component], reset, args.warmup, args.repeats, series)
            samples[(mode, component, series)].extend(values)
            raw.extend(dict(scenario=args.scenario, context=args.context, mode=mode, component=component,
                            series=series, trial=trial+1, sample=i, latency_ms=v) for i, v in enumerate(values))
            print(f"trial={trial+1} {mode} {component} {series}: p50={np.median(values):.4f} ms", flush=True)
    rows = []
    for mode in runners:
        rows.extend(compare_rows(samples, args.scenario, args.context, mode, args.trials, args.warmup,
                                 args.repeats, codec, state.capacity))
    return rows, raw, failures


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=("b1", "b2", "b3"), required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--tokenizer", default=MODEL)
    p.add_argument("--prompts", type=Path, default=ROOT / "data/prompts_wikitext.jsonl")
    p.add_argument("--calibration", type=Path,
                   default=ROOT / "results/261005_022642_exp-a_job-2392257/analysis/calibration.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=("eager", "graph"), default=["eager", "graph"])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--seed", type=int, default=12345)
    return p


def main():
    p = parser()
    args = p.parse_args()
    region(args.scenario, args.context)
    if min(args.warmup, args.repeats, args.trials) < 1 or len(args.modes) != len(set(args.modes)):
        p.error("Repetition counts must be positive and modes unique")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA GPU with BF16 support required")
    if os.environ.get("SLURMD_NODENAME", platform.node()) == "cs-gpu-01":
        raise RuntimeError("Refusing excluded node cs-gpu-01")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    records = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    evaluation = [r for r in records if r["split"] == "evaluation"]
    stream = [token for r in evaluation for token in tokenizer.encode(r["text"], add_special_tokens=False)]
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    sequence = build_sequence(stream, bos, args.context)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    config = model.config
    if config.model_type != "llama" or config.hidden_size // config.num_attention_heads % 64:
        raise ValueError("Only Llama with head dimension divisible by 64 is supported")
    if args.context + (0 if args.scenario == "b1" else 64 if args.scenario == "b3" else 1) > config.max_position_embeddings:
        raise ValueError("Requested context exceeds the model position limit")
    intervals = json.loads(args.calibration.read_text())
    starts = [intervals[f"layer_{layer:02d}_{kind}"] for layer in range(config.num_hidden_layers) for kind in ("K", "V")]
    if any(type(start) is not int or not 0 <= start <= 249 for start in starts):
        raise ValueError("Invalid calibration interval")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("KV_EXPERIMENT", f"exp-b-{args.scenario}")
    provenance = new_metadata()
    metadata = dict(**provenance, settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    node=platform.node(), torch=torch.__version__, cuda=torch.version.cuda,
                    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                    layers=config.num_hidden_layers, kv_heads=config.num_key_value_heads,
                    head_dim=config.hidden_size // config.num_attention_heads, interval_starts=starts,
                    input_token_sha256=hashlib.sha256(np.array(sequence, dtype=np.int64).tobytes()).hexdigest(),
                    input_files_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                        (args.prompts, args.calibration, Path(args.model) / "config.json")},
                    source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for folder in ("src", "csrc") for path in (ROOT / folder).glob("*") if path.is_file()},
                    gpu_status=subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,power.limit", "--format=csv"], text=True),
                    timing="Separate GPU event-span and synchronized wall samples. Reset and sync outside each unit. "
                           "Event spans include submission gaps. All codec allocations/layout outside codec timing; "
                           "layout measured separately. Model forward includes its own operations/temporary allocations. "
                           "Static KV is preallocated for both inference modes. No profiler, D2H or validation in timing.",
                    scope="Standalone isolated cost ratios, not an integrated slowdown. All layers/KV heads. "
                          "B2 restores past KV each step; B3 encodes only the new complete 64-token block.")
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    extension()
    torch.cuda.reset_peak_memory_stats()
    ids = torch.tensor([sequence], device="cuda")
    with torch.inference_mode():
        rows, raw, failures = run_case(model, ids, starts, args)
    for row in rows:
        row["run_id"] = provenance["run_id"]
        row["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
        row["peak_torch_reserved_bytes"] = torch.cuda.max_memory_reserved()
    for sample in raw:
        sample["run_id"] = provenance["run_id"]
    write_csv(args.output / "summary.csv", rows)
    write_csv(args.output / "latency_samples.csv", raw)
    (args.output / "graph_status.json").write_text(json.dumps(dict(failures=failures), indent=2)+"\n")
    report = [f"# Experiment {args.scenario.upper()}, context {args.context}", "", metadata["scope"], metadata["timing"], "",
              f"Warm-up {args.warmup}; {args.repeats} samples × {args.trials} trials per component/mode/timer.", "",
              "| mode | timer | inference p50 ms | codec p50 ms | codec/inference | layout p50 ms |",
              "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        report.append(f"| {row['mode']} | {row['series']} | {row['inference_p50']:.4f} | {row['codec_p50']:.4f} | "
                      f"{row['codec_to_inference_ratio']:.2%} | {row['layout_p50']:.4f} |")
    if failures:
        report.extend(["", "Graph unavailable; no mixed-mode ratio was computed.", json.dumps(failures, ensure_ascii=False)])
    (args.output / "report.md").write_text("\n".join(report)+"\n")
    (args.output / "COMPLETE").touch()


if __name__ == "__main__":
    main()
