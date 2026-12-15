"""Profile one kv_pressure live run directory -> JSON on stdout.

Session-level statistics and the time-averaged counts use only sessions that ended with a
`complete` event. Sessions that crashed (`error` event or no terminal event) are left out so
that their unfinished calls do not stay counted as "generating" after the session is gone;
they are listed in `excluded_sessions`. Engine-side counters still include their requests.
"""
import collections
import glob
import json
import sys

d = sys.argv[1].rstrip("/")


def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * (len(a) - 1) + 0.5))] if a else None


def dist(a):
    return {"n": len(a), "p50": q(a, .5), "p90": q(a, .9), "p99": q(a, .99), "max": max(a) if a else None,
            "mean": sum(a) / len(a) if a else None}


s = json.load(open(d + "/summary.json"))
P = json.load(open(d + "/pressure.json"))
M = json.load(open(d + "/manifest.json"))
out = {"dir": d.split("/")[-1], "mode": s["mode"], "concurrency": s["concurrency"],
       "completed": s["completed_sessions"], "expected": s["expected_sessions"],
       "crashed": len(s["session_errors"]), "calls": s["calls"], "elapsed_s": s["elapsed_s"],
       "exit_statuses": s["exit_statuses"], "ttft_p50": s["ttft_p50_s"], "ttft_p95": s["ttft_p95_s"],
       "manifest": {k: M.get(k) for k in ("hybrid_kv_policy", "max_num_seqs", "cpus", "memory_mb", "context_limit",
                                          "agent_steps", "host", "hostname", "node")}}

prompt, sess_max, append, outtok, idle, steps, dur, latency, ttft_resume, cached_frac = ([] for _ in range(10))
# timeline events: (ns, kind, delta)
tl = []
ctx_tl = []  # (ns, session, context_tokens) for live-session context sum
starts, ends = [], []
BYTES_MUSE_FULL = 13 * 2 * 128 * 2 * 2       # 13 full layers, 2 KV heads, K+V, bf16
BYTES_MUSE_SW = 39 * 2 * 128 * 2 * 2          # per token up to 2048 window
excluded = []
for f in sorted(glob.glob(d + "/kvp-s*.jsonl")):
    with open(f, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 4096))
        tail = fh.read().decode("utf-8", "replace")
    if '"event": "complete"' not in tail:
        excluded.append(f.rsplit("/", 1)[-1].removesuffix(".jsonl"))
        continue
    ps = []
    req = {}
    w = {}
    st = en = None
    sid = None
    for line in open(f):
        e = json.loads(line)
        ev = e["event"]
        if ev == "tokens":
            continue
        sid = e["session"]
        if ev == "session_start":
            st = e["ns"]
            tl.append((st, "active", 1))
            ctx_tl.append((st, sid, 0))
        elif ev == "request":
            req[e["call"]] = e["ns"]
            tl.append((e["ns"], "gen", 1))
        elif ev == "response":
            u = e["usage"]
            ps.append(u["prompt_tokens"])
            prompt.append(u["prompt_tokens"])
            outtok.append(u["completion_tokens"])
            if len(ps) > 1:
                append.append(e["appended_tokens"])
            if e["call"] in req:
                latency.append((e["ns"] - req[e["call"]]) / 1e9)
                tl.append((e["ns"], "gen", -1))
            ctx_tl.append((e["ns"], sid, u["prompt_tokens"] + u["completion_tokens"]))
        elif ev == "tool_wait_start":
            w[e["call"]] = e["ns"]
            tl.append((e["ns"], "tool", 1))
        elif ev == "tool_wait_end" and e["call"] in w:
            idle.append((e["ns"] - w[e["call"]]) / 1e9)
            tl.append((e["ns"], "tool", -1))
        elif ev in ("complete", "error"):
            en = e["ns"]
            tl.append((en, "active", -1))
            ctx_tl.append((en, sid, None))
            if ev == "complete":
                steps.append(e.get("steps") or len(ps))
    if ps:
        sess_max.append(max(ps))
    if st and en:
        dur.append((en - st) / 60e9)
        starts.append(st)
        ends.append(en)

out["excluded_sessions"] = excluded
out.update(prompt_tokens=dist(prompt), session_max_prompt=dist(sess_max), append_tokens=dist(append),
           output_tokens=dist(outtok), tool_idle_s=dist(idle), steps=dist(steps), session_minutes=dist(dur),
           call_latency_s=dist(latency), wall_min=(max(ends) - min(starts)) / 60e9)
out["sum_prompt_tokens"] = sum(prompt)
out["sum_output_tokens"] = sum(outtok)

# time-weighted counts
tl.sort()
cnt = collections.Counter()
area = collections.Counter()
full_time = 0.0
t0 = tl[0][0]
prev = t0
peak = collections.Counter()
for ns, kind, dlt in tl:
    dt = (ns - prev) / 1e9
    for k in ("active", "gen", "tool"):
        area[k] += cnt[k] * dt
    if cnt["active"] >= s["concurrency"]:
        full_time += dt
    prev = ns
    cnt[kind] += dlt
    peak[kind] = max(peak[kind], cnt[kind])
T = (prev - t0) / 1e9
out["time_avg"] = {k: area[k] / T for k in area}
out["peak_count"] = dict(peak)
out["frac_time_full"] = full_time / T

# live-session context sum (all live sessions' latest context), peak
ctx_tl.sort(key=lambda x: x[0])
cur = {}
tot = 0
peak_ctx = (0, 0)
muse_bytes = lambda t: BYTES_MUSE_FULL * t + BYTES_MUSE_SW * min(t, 2048)
peak_muse = 0
cur_muse = 0
area_ctx = 0.0
prev = ctx_tl[0][0]
for ns, sid, c in ctx_tl:
    area_ctx += tot * (ns - prev) / 1e9
    prev = ns
    old = cur.pop(sid, 0)
    tot -= old
    cur_muse -= muse_bytes(old) if old else 0
    if c is not None:
        cur[sid] = c
        tot += c
        cur_muse += muse_bytes(c)
    if tot > peak_ctx[0]:
        peak_ctx = (tot, len(cur))
    peak_muse = max(peak_muse, cur_muse)
out["live_context_tokens"] = {"peak": peak_ctx[0], "sessions_at_peak": peak_ctx[1],
                              "time_avg": area_ctx / ((prev - ctx_tl[0][0]) / 1e9)}
out["live_context_muse_hma_gib_peak"] = peak_muse / 2**30

# engines
engines = {}
peakm = collections.defaultdict(float)
for line in open(d + "/metrics.jsonl"):
    e = json.loads(line)
    for k, v in e["values"].items():
        for key in ("kv_cache_usage_perc", "num_requests_running", "num_requests_waiting{",
                    'reason="capacity"'):
            if key in k:
                peakm[(e["engine"], key)] = max(peakm[(e["engine"], key)], v)
for role, r in P.items():
    rel = {}
    ages = []
    nevict = 0
    frees = []
    for line in open(f"{d}/{role}-engine.jsonl"):
        e = json.loads(line)
        ev = e["event"]
        if ev == "release":
            for b, h, _ in e["blocks"]:
                rel[(b, h)] = e["ns"]
        elif ev == "evicted":
            nevict += 1
            t = rel.get((e["block"], e["old_hash"]))
            if t:
                ages.append((e["ns"] - t) / 1e9)
        elif ev == "sample":
            frees.append(e["free"])
    deltas = s.get(role + "_counter_deltas", {})
    src = {k.split('source="')[1].split('"')[0]: v for k, v in deltas.items() if "source=" in k}
    total = sum(src.values()) or 1
    nixl = sum(v for k, v in deltas.items() if "nixl_bytes" in k)
    tb = r["total_blocks"]
    engines[role] = {
        "total_blocks": tb, "min_free": r["min_sampled_free_blocks"],
        "peak_used_frac": 1 - r["min_sampled_free_blocks"] / tb,
        "mean_used_frac": 1 - (sum(frees) / len(frees)) / tb if frees else None,
        "metric_peak_kv_usage": peakm[(role, "kv_cache_usage_perc")],
        "peak_running": peakm[(role, "num_requests_running")],
        "peak_waiting": peakm[(role, "num_requests_waiting{")],
        "peak_waiting_capacity": peakm[(role, 'reason="capacity"')],
        "idle_windows": r["idle_windows"], "windows_with_eviction": r["windows_with_eviction"],
        "unobserved_windows": r.get("unobserved_windows"),
        "preemptions": r["preemptions"], "kv_denied": len(r["kv_denied_to_admission_ms"]),
        "evicted_blocks": nevict, "evicted_matched": len(ages),
        "evict_age_s": dist(ages),
        "prompt_src": src, "cache_hit_frac": src.get("local_cache_hit", 0) / total,
        "external_frac": src.get("external_kv_transfer", 0) / total, "nixl_bytes": nixl,
        "resume_ttft_p50": r.get("resumption_ttft_p50_s"), "resume_ttft_p95": r.get("resumption_ttft_p95_s"),
    }
out["engines"] = engines
print(json.dumps(out))
