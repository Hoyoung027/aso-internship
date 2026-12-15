"""Per-step prefix / append / output token statistics for kv_pressure live runs.

For every model call (step) of every session that ended with `complete`:
  prefix = tokens shared with the previous call's prompt + output (`common_prefix`, 0 on step 0)
  append = new input tokens this call (`appended_tokens` = prompt_tokens - prefix)
  output = generated tokens (`usage.completion_tokens`)

Usage:
  python token_stats.py OUT_DIR RUN_DIR [RUN_DIR ...]
Writes OUT_DIR/steps.csv (one row per step) and OUT_DIR/stats.json (Avg/P25/P50/P90/P99 per run and pooled).
Plots: run plot_token_stats.py on OUT_DIR.
"""
import csv
import glob
import json
import sys
from pathlib import Path


def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * (len(a) - 1) + 0.5))]


def stats(a):
    return {"n": len(a), "avg": sum(a) / len(a), "p25": q(a, .25), "p50": q(a, .5), "p90": q(a, .9), "p99": q(a, .99)}


def run_label(d):
    name = Path(d).name.split("_live_")[1].split("_r1")[0]
    return name


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rows = []
for d in sys.argv[2:]:
    label = run_label(d)
    for f in sorted(glob.glob(f"{d}/kvp-s*.jsonl")):
        steps = []
        done = False
        for line in open(f):
            if '"tokens"' in line:
                continue
            e = json.loads(line)
            if e["event"] == "response":
                u = e["usage"]
                steps.append((e["common_prefix"], e["appended_tokens"], u["completion_tokens"], u["prompt_tokens"]))
            elif e["event"] == "complete":
                done = True
        if not done:
            continue
        session = Path(f).stem
        for i, (pre, app, outt, prompt) in enumerate(steps):
            rows.append({"run": label, "session": session, "step": i, "prefix": pre, "append": app,
                         "output": outt, "prompt": prompt})

with open(out / "steps.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

result = {}
for label in sorted({r["run"] for r in rows}) + ["all"]:
    sel = [r for r in rows if label == "all" or r["run"] == label]
    later = [r for r in sel if r["step"] > 0]
    result[label] = {
        "sessions": len({(r["run"], r["session"]) for r in sel}), "steps": len(sel),
        "prefix": stats([r["prefix"] for r in sel]),
        "append": stats([r["append"] for r in sel]),
        "output": stats([r["output"] for r in sel]),
        "append_excl_step0": stats([r["append"] for r in later]),
        "prefix_share_of_input": sum(r["prefix"] for r in sel) / sum(r["prompt"] for r in sel),
    }
json.dump(result, open(out / "stats.json", "w"), indent=1)
for k, v in result.items():
    print(k, v["sessions"], v["steps"], {t: round(v[t]["p50"]) for t in ("prefix", "append", "output")},
          f"share={v['prefix_share_of_input']:.3f}")
