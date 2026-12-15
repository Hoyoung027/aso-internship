"""Run live Muse tool-calling sessions against the measured vLLM engines."""
import argparse
import hashlib
import json
import math
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from importlib.resources import files

import yaml
from live_agent import LiveAgent, LiveEnvironment, LiveModel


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
    prefixes = ("vllm:kv_cache_usage_perc", "vllm:num_requests_", "vllm:num_preemptions_total",
                "vllm:prompt_tokens_by_source_total", "vllm:nixl_bytes_transferred_sum")
    values = {}
    for line in r.text.splitlines():
        if line.startswith(prefixes):
            series, value = line.rsplit(" ", 1)
            values[series] = float(value)
    return values


def arrival_offsets(count, rate_per_min, seed):
    """Seconds after start at which sessions arrive: a Poisson process with the given rate."""
    rng, t, out = random.Random(f"poisson-{seed}"), 0.0, []
    for _ in range(count):
        t += rng.expovariate(rate_per_min / 60)
        out.append(t)
    return out


def run_session(task, session, args, arrival_ns=None):
    engine = "decode" if args.prefill_port else f"replica{session % 2}"
    port = args.replica_port if engine == "replica1" else args.port
    path = args.result / f"kvp-s{session:03d}.jsonl"
    cfg = args.config
    with http_client() as client, path.open("x", buffering=1) as log:
        def event(name, **fields):
            log.write(json.dumps(dict(event=name, ns=time.time_ns(), session=session, engine=engine,
                                      instance_id=task["instance_id"], **fields)) + "\n")

        model = LiveModel(client, (port, args.prefill_port), session, event, args.max_model_len,
                          model_name="muse-pressure",
                          observation_template=cfg["model"]["observation_template"],
                          format_error_template=cfg["model"]["format_error_template"])
        started = time.time_ns()
        if arrival_ns is not None:
            # Positive only when every slot was busy at arrival (--concurrency cap reached).
            args.start_delays.append((started - arrival_ns) / 1e9)
        event("session_start", arrival_ns=arrival_ns)
        env = LiveEnvironment(image=task["local_image"], cwd="/testbed",
                              exec_args=["--containall", "--cleanenv", "--no-mount", "cwd,bind-paths"],
                              env=cfg["environment"]["env"], timeout=cfg["environment"]["timeout"],
                              sandbox_build_retries=1)
        env.model = model
        try:
            agent = LiveAgent(model, env, **(cfg["agent"] | {"step_limit": args.steps, "cost_limit": 0}))
            info = agent.run(task["problem_statement"])
            event("complete", exit_status=info["exit_status"], steps=agent.n_calls)
            return model.times, info["exit_status"]
        except Exception as exc:
            event("error", error=repr(exc))
            raise
        finally:
            env.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("concurrency", type=int,
                        help="Closed loop: sessions kept in flight. Poisson: safety cap on active sessions")
    parser.add_argument("port", type=int)
    routing = parser.add_mutually_exclusive_group(required=True)
    routing.add_argument("--prefill-port", type=int)
    routing.add_argument("--replica-port", type=int)
    parser.add_argument("--repeat", type=int, choices=(1,), default=1)
    parser.add_argument("--steps", type=int, default=250, help="mini-swe-agent step limit (model calls per session)")
    parser.add_argument("--max-model-len", type=int, required=True, help="The engines' --max-model-len")
    parser.add_argument("--limit", type=int, help="Run only the first N shuffled tasks (smoke tests)")
    parser.add_argument("--rate", type=float,
                        help="Poisson session arrivals per minute (open loop); omit for the closed loop")
    parser.add_argument("--max-session-errors", type=float, default=0.1,
                        help="Fail the condition if more than this fraction of sessions crash")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Use at least two steps to observe resumptions")
    if args.concurrency < 1 or (args.rate is not None and args.rate <= 0):
        parser.error("concurrency and --rate must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.config = yaml.safe_load(files("minisweagent").joinpath("config/benchmarks/swebench.yaml").read_text())
    tasks = json.loads((args.directory / "tasks.json").read_text())
    if not tasks or len({t["instance_id"] for t in tasks}) != len(tasks):
        raise ValueError("Expected distinct SWE-bench Verified tasks in tasks.json")
    random.Random(args.repeat).shuffle(tasks)
    tasks = tasks[:args.limit]
    cohort = [(t["instance_id"], t["problem_statement"], t["image"]) for t in tasks]
    digest = hashlib.sha256(json.dumps(sorted(cohort)).encode()).hexdigest()
    offsets = arrival_offsets(len(tasks), args.rate, args.repeat) if args.rate else None
    args.start_delays = []
    exits = Counter()
    report = dict(workload="live", expected_sessions=len(tasks), concurrency=args.concurrency,
                  cohort_sha256=digest, completed_sessions=0, calls=0, errors=[], session_errors=[],
                  agent_steps=args.steps, max_model_len=args.max_model_len, task_limit=args.limit,
                  mode="pd" if args.prefill_port else "integrated", repeat=args.repeat,
                  session_order=[t["instance_id"] for t in tasks],
                  arrival="poisson" if args.rate else "closed", arrival_rate_per_min=args.rate,
                  arrival_offsets_s=offsets)
    stop = threading.Event()
    ports = {"decode" if args.prefill_port else "integrated": args.port}
    if args.replica_port:
        ports = {"replica0": args.port, "replica1": args.replica_port}
    if args.prefill_port:
        ports["prefill"] = args.prefill_port

    sample_failures = Counter()

    def sample():
        # A slow or failed /metrics scrape under heavy load skips that sample instead of ending sampling.
        with http_client() as client, (args.result / "metrics.jsonl").open("x", buffering=1) as log:
            while True:
                for name, port in ports.items():
                    try:
                        values = metrics(client, port)
                    except Exception as exc:
                        sample_failures[name] += 1
                        report["metrics_last_error"] = repr(exc)[:300]
                        continue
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
                work = {}
                for i, task in enumerate(tasks):
                    arrival_ns = None
                    if offsets:
                        time.sleep(max(0.0, start + offsets[i] - time.monotonic()))
                        arrival_ns = time.time_ns()
                    work[pool.submit(run_session, task, i, args, arrival_ns)] = task["instance_id"]
                for future in as_completed(work):
                    try:
                        session_times, exit_status = future.result()
                        times.extend(session_times)
                        exits[exit_status] += 1
                        report["completed_sessions"] += 1
                    except Exception as exc:
                        report["session_errors"].append(dict(instance=work[future], error=repr(exc)))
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
    if len(report["session_errors"]) > args.max_session_errors * len(tasks):
        report["errors"].append(dict(component="sessions", error=f"{len(report['session_errors'])} of {len(tasks)} sessions crashed"))
    if offsets:
        delays = args.start_delays
        report.update(cap_delayed_sessions=sum(d > 1 for d in delays), max_start_delay_s=max(delays, default=0))
    report["metrics_sample_failures"] = dict(sample_failures)
    report.update(elapsed_s=time.monotonic()-start, calls=len(times), exit_statuses=dict(exits),
                  ttft_p50_s=times[math.ceil(.50*len(times))-1] if times else None,
                  ttft_p95_s=times[math.ceil(.95*len(times))-1] if times else None)
    (args.result / "summary.json").write_text(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit("Incomplete measurement; see summary.json")


if __name__ == "__main__":
    main()
