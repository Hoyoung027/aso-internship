"""Replay a fixed cohort with a bounded number of closed-loop agent sessions."""
import argparse
import hashlib
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from prometheus_client.parser import text_string_to_metric_families


def common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def http_client():
    client = requests.Session()
    client.trust_env = False
    return client


def checked(response):
    if not response.ok:
        raise RuntimeError(f"{response.url} HTTP {response.status_code}: {response.text[:1000]}")
    return response


def metrics(client, port):
    r = checked(client.get(f"http://127.0.0.1:{port}/metrics", timeout=15))
    return {s.name + json.dumps(s.labels, sort_keys=True): s.value
            for family in text_string_to_metric_families(r.text) for s in family.samples
            if s.name.startswith(("vllm:kv_cache_usage_perc", "vllm:num_requests_", "vllm:num_preemptions_total",
                                  "vllm:prompt_tokens_by_source_total", "vllm:nixl_bytes_transferred_sum"))}


def run_session(path, session, args):
    trace = json.loads(path.read_text())
    rid_base = f"kvp-s{session:02d}"
    port = args.replica_port if args.replica_port and session % 2 else args.port
    engine = f"replica{session % 2}" if args.replica_port else ("decode" if args.prefill_port else "integrated")
    previous = []
    times = []
    with http_client() as client, (args.result / f"{rid_base}.jsonl").open("x", buffering=1) as log:
        def event(name, **fields):
            log.write(json.dumps(dict(event=name, ns=time.time_ns(), session=session, engine=engine,
                                      instance_id=trace["instance_id"], **fields)) + "\n")

        for turn_id, turn in enumerate(trace["turns"]):
            key = f"{rid_base}-t{turn_id:03d}"
            prompt, expected = turn["prompt"], turn["output"]
            body = dict(model="muse-pressure", prompt=prompt, temperature=0, add_special_tokens=False,
                        return_token_ids=True, ignore_eos=True)
            url = "http://127.0.0.1:{}/v1/completions"
            prefix = common_prefix(previous, prompt)
            event("request", call=key, prompt_tokens=len(prompt), common_prefix=prefix,
                  appended_tokens=len(prompt)-prefix, expected_output=len(expected))
            start = time.monotonic()
            if args.prefill_port:
                pre = checked(client.post(url.format(args.prefill_port), json=dict(
                    body, request_id=key+"-p", max_tokens=1, kv_transfer_params={"do_remote_decode": True}
                ), timeout=600)).json()
                handoff = pre.get("kv_transfer_params") or {}
                if not (handoff.get("do_remote_prefill") and any(handoff.get("remote_block_ids") or [])):
                    raise RuntimeError(f"{key}: missing NIXL remote blocks")
                event("handoff", call=key, server_id=pre["id"], remote_request_id=handoff["remote_request_id"],
                      blocks=sum(map(len, handoff["remote_block_ids"])), usage=pre.get("usage"))
                body["kv_transfer_params"] = handoff
            output, usage, ttft = [], None, None
            with client.post(url.format(port), json=dict(
                body, request_id=key+"-d", stream=True, stream_options={"include_usage": True},
                max_tokens=len(expected)), stream=True, timeout=600) as response:
                checked(response)
                done = False
                for raw in response.iter_lines(chunk_size=512):
                    if not raw.startswith(b"data: "):
                        continue
                    if raw == b"data: [DONE]":
                        done = True
                        break
                    part = json.loads(raw[6:])
                    if "error" in part:
                        raise RuntimeError(str(part["error"]))
                    usage = part.get("usage") or usage
                    for choice in part.get("choices", []):
                        ids = choice.get("token_ids") or []
                        if ids:
                            if ttft is None:
                                ttft = time.monotonic() - start
                            output.extend(ids)
                            event("tokens", call=key, count=len(ids))
            if not done or len(output) != len(expected) or not usage or usage["prompt_tokens"] != len(prompt):
                raise RuntimeError(f"{key}: incomplete stream or mismatched token counts")
            times.append(ttft)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            event("response", call=key, ttft_s=ttft, elapsed_s=time.monotonic()-start, usage=usage,
                  cached_prompt_tokens=cached,
                  computed_prompt_tokens=len(prompt)-cached if cached is not None else None,
                  generated_ids=output, matches_capture=output == expected)
            previous = prompt + output
            if turn_id + 1 < len(trace["turns"]) and turn["tools"]:
                delay = sum(t["duration_s"] for t in turn["tools"])
                event("tool_wait_start", call=key, seconds=delay, context=len(previous))
                time.sleep(delay)
                event("tool_wait_end", call=key)
        event("complete")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("concurrency", type=int, choices=[1, 2, 4, 8, 16, 32])
    parser.add_argument("port", type=int)
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--prefill-port", type=int)
    routing.add_argument("--replica-port", type=int)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--max-model-len", type=int, required=True)
    args = parser.parse_args()
    tasks = json.loads((args.traces.parent / "tasks.json").read_text())
    paths = [args.traces / (t["instance_id"] + ".json") for t in tasks]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected distinct SWE-bench sessions in tasks.json")
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        trace = json.loads(raw)
        if trace["instance_id"] != path.stem or not any(t["tools"] for t in trace["turns"][:-1]):
            raise ValueError(f"Invalid multi-turn trace: {path}")
        if any(len(t["prompt"])+len(t["output"]) > args.max_model_len for t in trace["turns"]):
            raise ValueError(f"Increase MAX_MODEL_LEN for {path.stem}")
    report = dict(expected_sessions=len(paths), concurrency=args.concurrency, cohort_sha256=digest.hexdigest(), completed_sessions=0,
                  calls=0, errors=[], mode="pd" if args.prefill_port else "integrated")
    random.Random(args.repeat).shuffle(paths)
    report.update(repeat=args.repeat, session_order=[p.stem for p in paths])
    stop = threading.Event()
    ports = {"decode" if args.prefill_port else "integrated": args.port}
    if args.replica_port:
        ports = {"replica0": args.port, "replica1": args.replica_port}
    if args.prefill_port:
        ports["prefill"] = args.prefill_port

    def sample():
        with http_client() as client, (args.result / "metrics.jsonl").open("x", buffering=1) as log:
            while True:
                for name, port in ports.items():
                    values = metrics(client, port)
                    log.write(json.dumps(dict(ns=time.time_ns(), engine=name, values=values))+"\n")
                if stop.wait(1):
                    break

    with http_client() as client:
        baseline = {name: metrics(client, port) for name, port in ports.items()}
    times = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as monitor:
        sampling = monitor.submit(sample)
        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                work = {pool.submit(run_session, path, i, args): path.stem for i, path in enumerate(paths)}
                for future in as_completed(work):
                    try:
                        times.extend(future.result())
                        report["completed_sessions"] += 1
                    except Exception as exc:
                        report["errors"].append(dict(instance=work[future], error=repr(exc)))
        finally:
            stop.set()
            try:
                sampling.result()
            except Exception as exc:
                report["errors"].append(dict(component="metrics", error=repr(exc)))
    times.sort()
    with http_client() as client:
        for name, port in ports.items():
            end = metrics(client, port)
            delta = {key: value - baseline[name].get(key, 0) for key, value in end.items()
                     if key.startswith(("vllm:num_preemptions_total", "vllm:prompt_tokens_by_source_total",
                                        "vllm:nixl_bytes_transferred_sum"))}
            report[name + "_counter_deltas"] = delta
            if name == "decode":
                size = sum(v for k, v in delta.items() if k.startswith("vllm:nixl_bytes_transferred_sum"))
                hits = sum(v for k, v in delta.items() if "external_kv_transfer" in k)
                if size <= 0 or hits <= 0:
                    report["errors"].append(dict(component="handoff", error="No measured NIXL bytes or external hits"))
    report.update(elapsed_s=time.monotonic()-start, calls=len(times),
                  ttft_p50_s=times[math.ceil(.50*len(times))-1] if times else None,
                  ttft_p95_s=times[math.ceil(.95*len(times))-1] if times else None)
    (args.result / "summary.json").write_text(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit("Incomplete measurement; see summary.json")


if __name__ == "__main__":
    main()
