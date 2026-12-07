"""Join client and scheduler events from a single cold-start load condition."""
import argparse
import csv
import json
import math
import re
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import median

CALL = re.compile(r"kvp-s\d+-t\d+")


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def summarize(root):
    waits, resumed = {}, {}
    engines = {}
    token_times = defaultdict(list)
    for path in sorted(root.glob("kvp-s*.jsonl")):
        for e in rows(path):
            key = e.get("call")
            if key:
                engines[key] = e.get("engine")
            if e["event"] == "tool_wait_start":
                waits[key] = [e["ns"], None]
            elif e["event"] == "tool_wait_end":
                waits[key][1] = e["ns"]
            elif e["event"] == "tokens":
                token_times[key].append(e["ns"])
            elif e["event"] == "response":
                resumed[key] = e["ttft_s"]
    report = {}
    for path in sorted(root.glob("*-engine.jsonl")):
        role = path.name.split("-")[0]
        role_waits = {k: v for k, v in waits.items() if not role.startswith("replica") or engines[k] == role}
        released = {}
        evictions = defaultdict(list)
        denied_since = {}
        queue_wait = defaultdict(float)
        preemptions = []
        releases_missing = 0
        samples = []
        total_blocks = None
        for e in rows(path):
            match = CALL.search(e.get("request_id") or "")
            key = match.group() if match else None
            name = e["event"]
            if name == "capacity":
                total_blocks = e["total_blocks"]
            elif name == "sample":
                samples.append(e["free"])
            elif name == "release" and key and e["status"].startswith("FINISHED"):
                released[key] = e
            elif name == "evicted":
                evictions[(e["block"], e["old_hash"])].append(e["ns"])
            elif name == "kv_denied" and e["status"] == "WAITING" and key:
                denied_since.setdefault(key, e["ns"])
            elif name == "allocated" and key in denied_since:
                queue_wait[key] += (e["ns"] - denied_since.pop(key)) / 1e6
            elif name == "preempted" and key and e["allocator_request"]:
                preemptions.append((key, e["ns"]))
        idle = []
        for key, (begin, end) in role_waits.items():
            if key not in released or end is None:
                releases_missing += 1
                continue
            release = released[key]
            if release["ns"] > end:
                releases_missing += 1
                continue
            lost = before_start = 0
            for block, bhash, _ in release["blocks"]:
                times = evictions[(block, bhash)]
                i = bisect_left(times, release["ns"])
                if i < len(times) and times[i] <= end:
                    if times[i] >= begin:
                        lost += 1
                    else:
                        before_start += 1
            count = len(release["blocks"])
            idle.append(dict(call=key, cached_blocks_at_release=count,
                             released_reclaimable_blocks=sum(refs == 0 for _, _, refs in release["blocks"]),
                             cached_blocks_at_wait_start=count-before_start if release["ns"] <= begin else None,
                             original_blocks_retained_at_wait_end=count-lost-before_start, evictions_in_wait=lost))
        gaps = []
        for key, ts in preemptions:
            times = token_times[key]
            i = bisect_left(times, ts)
            if 0 < i < len(times):
                gaps.append((times[i] - times[i-1]) / 1e6)
        resume_ttft = []
        for call in role_waits:
            base, idx = call.rsplit("t", 1)
            next_call = f"{base}t{int(idx)+1:03d}"
            if next_call in resumed:
                resume_ttft.append(resumed[next_call])
        report[role] = dict(total_blocks=total_blocks, min_sampled_free_blocks=min(samples, default=None),
                            idle_windows=len(role_waits), unobserved_windows=releases_missing,
                            windows_with_eviction=sum(x["evictions_in_wait"] > 0 for x in idle),
                            windows=idle, kv_denied_to_admission_ms=queue_wait,
                            pending_without_admission=list(denied_since),
                            preemptions=len(preemptions), preempted_calls=sorted({k for k, _ in preemptions}),
                            client_interchunk_gaps_across_preemption_ms=gaps,
                            completed_calls=sum(not role.startswith("replica") or engines[k] == role for k in resumed), resumption_ttft_p50_s=median(resume_ttft) if resume_ttft else None,
                            resumption_ttft_p95_s=sorted(resume_ttft)[math.ceil(.95*len(resume_ttft))-1] if resume_ttft else None)
    if not report or any(e["total_blocks"] is None for e in report.values()):
        raise RuntimeError("Missing scheduler instrumentation")
    (root / "pressure.json").write_text(json.dumps(report, indent=2))


def compare(roots):
    records = []
    seen = set()
    for root in roots:
        summary = json.loads((root / "summary.json").read_text())
        crashed = len(summary.get("session_errors", []))
        if summary["errors"] or summary["completed_sessions"] + crashed != summary.get("expected_sessions", 32):
            raise ValueError(f"Incomplete condition: {root}")
        manifest = json.loads((root / "manifest.json").read_text())
        hybrid = manifest.get("hybrid_kv_policy", "auto")
        condition = (summary["mode"], summary["concurrency"], summary.get("repeat", 0), hybrid,
                     summary.get("arrival_rate_per_min"))
        if condition in seen:
            raise ValueError(f"Select one run per condition: {condition}")
        seen.add(condition)
        for role, data in json.loads((root / "pressure.json").read_text()).items():
            records.append(dict(workload=summary.get("workload", "replay"), cohort=summary["cohort_sha256"], hybrid_kv=hybrid,
                                arrival_rate_per_min=condition[4],
                                mode=condition[0], concurrency=condition[1],
                                repeat=condition[2], engine=role, sessions=summary["completed_sessions"],
                                crashed_sessions=crashed,
                                context_exceeded_sessions=summary.get("exit_statuses", {}).get("ContextExceeded", 0),
                                calls=data["completed_calls"], idle_windows=data["idle_windows"],
                                unobserved_windows=data["unobserved_windows"], evicted_windows=data["windows_with_eviction"],
                                preempted_calls=len(data["preempted_calls"]),
                                admission_delayed_calls=len(data["kv_denied_to_admission_ms"]),
                                resume_ttft_p50_s=data["resumption_ttft_p50_s"],
                                resume_ttft_p95_s=data["resumption_ttft_p95_s"]))
    if len({(r["workload"], r["cohort"]) for r in records}) != 1:
        raise ValueError("Runs used different cohorts")
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(sorted(records, key=lambda r: (r["hybrid_kv"], r["arrival_rate_per_min"] or 0, r["mode"], r["concurrency"], r["repeat"], r["engine"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="+")
    parser.add_argument("--compare", action="store_true", help="Print comparable completed conditions as CSV")
    args = parser.parse_args()
    if args.compare:
        compare(args.result)
    else:
        for root in args.result:
            summarize(root)
