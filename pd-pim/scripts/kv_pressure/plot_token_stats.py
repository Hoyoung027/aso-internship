"""Plot per-step prefix vs append tokens from token_stats.py output.

Usage: python plot_token_stats.py STATS_DIR RUN_LABEL   (e.g. integrated_c8)
Writes STATS_DIR/<RUN_LABEL>_prefix_vs_append.png and STATS_DIR/<RUN_LABEL>_prefix_share_by_step.png.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

SERIES = "#257de0"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

d = Path(sys.argv[1])
label = sys.argv[2]
rows = [r for r in csv.DictReader(open(d / "steps.csv")) if r["run"] == label]
prefix = [int(r["prefix"]) for r in rows]
append = [int(r["append"]) for r in rows]
sessions = len({r["session"] for r in rows})


def kfmt(v, _=None):
    if v == 0:
        return "0"
    return f"{v / 1024:.0f}k" if v >= 1024 else f"{v:.0f}"


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# 1. prefix vs append scatter (symlog base 2 so step 0 with prefix=0 stays visible)
fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
style(ax)
ax.scatter(prefix, append, s=6, color=SERIES, alpha=0.18, linewidths=0, rasterized=True)
ax.set_xscale("symlog", base=2, linthresh=1024, linscale=0.6)
ax.set_yscale("symlog", base=2, linthresh=1, linscale=0.4)
xt = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
yt = [0, 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536]
ax.xaxis.set_major_locator(FixedLocator(xt))
ax.yaxis.set_major_locator(FixedLocator(yt))
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(kfmt))
ax.yaxis.set_major_formatter(FuncFormatter(kfmt))
ax.set_xlim(-200, 160000)
ax.set_ylim(-0.3, 100000)
ax.set_xlabel("Prefix tokens (reused from previous step)", color=INK2, fontsize=10)
ax.set_ylabel("Append tokens (new input this step)", color=INK2, fontsize=10)
ax.set_title(f"Per-step prefix vs. append tokens — {label}\n{sessions} sessions, {len(rows):,} steps",
             color=INK, fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(d / f"{label}_prefix_vs_append.png")
plt.close(fig)

# 2. prefix share of input by step index, with session count below (same x axis)
by_step = defaultdict(list)
for r in rows:
    tot = int(r["prompt"])
    if tot:
        by_step[int(r["step"])].append(int(r["prefix"]) / tot)
steps = sorted(by_step)


def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * (len(a) - 1) + 0.5))]


med = [100 * q(by_step[s], .5) for s in steps]
p10 = [100 * q(by_step[s], .1) for s in steps]
p90 = [100 * q(by_step[s], .9) for s in steps]
cnt = [len(by_step[s]) for s in steps]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), dpi=160, sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.12})
style(a1)
style(a2)
a1.fill_between(steps, p10, p90, color=SERIES, alpha=0.18, linewidth=0)
a1.plot(steps, med, color=SERIES, linewidth=2)
a1.set_ylim(0, 101)
a1.set_ylabel("Prefix share of input (%)", color=INK2, fontsize=10)
a1.set_title(f"Prefix share of each step's input — {label}\nline = median across sessions, band = P10–P90",
             color=INK, fontsize=11, loc="left")
a1.annotate(f"step 1 median {med[1]:.1f}%", (1, med[1]), xytext=(25, 55), textcoords="data", color=INK2,
            fontsize=9, arrowprops={"arrowstyle": "-", "color": AXIS})
a2.bar(steps, cnt, width=1.0, color=SERIES, alpha=0.55, linewidth=0)
a2.set_ylabel("Sessions", color=INK2, fontsize=10)
a2.set_xlabel("Step index within session", color=INK2, fontsize=10)
a2.set_xlim(-1, max(steps) + 1)
fig.savefig(d / f"{label}_prefix_share_by_step.png", bbox_inches="tight")
plt.close(fig)
print("wrote", d / f"{label}_prefix_vs_append.png", d / f"{label}_prefix_share_by_step.png")
