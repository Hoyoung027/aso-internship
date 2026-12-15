"""Timelines for the PD KV 8 GiB Poisson run: active sessions and KV usage.

Usage: python plot_kv8g_timeline.py PD_RUN OUT_DIR
Writes OUT_DIR/kv8g_active_sessions_pd.png and OUT_DIR/kv8g_kv_usage_pd.png.
"""
import glob
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORANGE, GREEN = "#f47230", "#00b894"
BIN_S = 300  # 5-minute means for usage


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)


def sessions(run):
    starts, ends = {}, {}
    for f in glob.glob(f"{run}/kvp-s*.jsonl"):
        for line in open(f):
            if '"session_start"' in line[:40]:
                e = json.loads(line)
                starts[e["session"]] = e["ns"]
            elif '"complete"' in line[:40]:
                e = json.loads(line)
                ends[e["session"]] = e["ns"]
    return starts, ends


def usage_bins(engine_file, t0):
    """5-minute mean of used-block fraction from engine 'sample' events."""
    out = subprocess.run(["grep", "-a", '"sample"\\|"capacity"', engine_file],
                         capture_output=True, text=True).stdout
    total, bins = None, defaultdict(list)
    for line in out.splitlines():
        e = json.loads(line)
        if e["event"] == "capacity":
            total = e["total_blocks"]
        elif total:
            bins[int((e["ns"] - t0) / 1e9 // BIN_S)].append(1 - e["free"] / total)
    keys = sorted(bins)
    return [(k + 0.5) * BIN_S / 3600 for k in keys], [100 * sum(bins[k]) / len(bins[k]) for k in keys]


def plot_active(pd_run, out):
    starts, ends = sessions(pd_run)
    t0 = min(starts.values())
    ev = sorted([(v, 1) for v in starts.values()] + [(v, -1) for v in ends.values()])
    xs, ys, a = [0.0], [0], 0
    for t, d in ev:
        h = (t - t0) / 3.6e12
        xs += [h, h]
        ys += [a, a + d]
        a += d
    span = (max(ends.values()) - t0) / 3.6e12
    area = sum((xs[i + 1] - xs[i]) * ys[i] for i in range(len(xs) - 1))
    avg = area / span
    arrive = (max(starts.values()) - t0) / 60e9

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=170)
    style(ax)
    ax.plot(xs, ys, color=ORANGE, linewidth=2, label="Active sessions (PD, λ=14.2/min)")
    ax.axhline(avg, color=INK2, linewidth=1.2, linestyle="--")
    ax.text(span * 0.99, avg + 3, f"time-average {avg:.1f}", color=INK2, fontsize=9, ha="right")
    peak = max(ys)
    ph = xs[ys.index(peak)]
    ax.annotate(f"peak {peak}", (ph, peak), xytext=(10, -2), textcoords="offset points", color=INK, fontsize=9)
    ax.text(0.25, 8, f"all 150 sessions arrived within {arrive:.1f} min", color=INK2, fontsize=8)
    ax.set_xlim(0, span * 1.02)
    ax.set_ylim(0, 160)
    ax.set_xlabel("Elapsed time (hours)", color=INK2, fontsize=10)
    ax.set_ylabel("Active sessions", color=INK2, fontsize=10)
    ax.set_title("Active agent sessions over time — PD 1P1D, KV 8 GiB, Poisson λ=14.2/min",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out, f"avg={avg:.1f} peak={peak} span={span:.2f}h")


def plot_usage(pd_run, out):
    s, _ = sessions(pd_run)
    t0 = min(s.values())
    series = [("PD decode GPU", ORANGE, *usage_bins(f"{pd_run}/decode-engine.jsonl", t0)),
              ("PD prefill GPU", GREEN, *usage_bins(f"{pd_run}/prefill-engine.jsonl", t0))]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=170)
    style(ax)
    ax.axhline(100, color=AXIS, linewidth=1, linestyle="--")
    ax.text(0.1, 101.5, "KV pool full (8 GiB / 522,590 tokens per GPU)", color=INK2, fontsize=8)
    for name, color, x, y in series:
        ax.plot(x, y, color=color, linewidth=2, label=name)
    ax.set_xlim(0, max(x[-1] for _, _, x, _ in series) * 1.02)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Elapsed time (hours)", color=INK2, fontsize=10)
    ax.set_ylabel("KV cache usage, 5-min mean (%)", color=INK2, fontsize=10)
    ax.set_title("KV cache usage over time — PD 1P1D, KV 8 GiB, Poisson λ=14.2/min",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right", bbox_to_anchor=(1, 0.93))
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    pd_run, out_dir = sys.argv[1], Path(sys.argv[2])
    plot_active(pd_run, out_dir / "kv8g_active_sessions_pd.png")
    plot_usage(pd_run, out_dir / "kv8g_kv_usage_pd.png")
