"""Peak KV cache usage vs closed-loop concurrency (from results/profile_closed_loop/*.json).

Usage: python plot_kv_usage.py PROFILE_DIR OUT_PNG
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
prof, out = Path(sys.argv[1]), sys.argv[2]
levels = [8, 16, 32, 64, 128]


def load(mode, c):
    return json.load(open(prof / f"{mode}_c{c}.json"))["engines"]


series = [
    ("Integrated (busier replica)", "#257de0", "o",
     [100 * max(e["peak_used_frac"] for e in load("integrated", c).values()) for c in levels]),
    ("PD decode GPU", "#f47230", "s", [100 * load("pd", c)["decode"]["peak_used_frac"] for c in levels]),
    ("PD prefill GPU", "#00b894", "^", [100 * load("pd", c)["prefill"]["peak_used_frac"] for c in levels]),
]
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=170)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
ax.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=INK2, labelsize=9)
ax.axhline(100, color=AXIS, linewidth=1, linestyle="--")
ax.text(8, 101.5, "KV pool full (33.4 GiB / ~2.19M tokens per GPU)", color=INK2, fontsize=8)
for name, color, marker, ys in series:
    ax.plot(levels, ys, color=color, linewidth=2, marker=marker, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=name)
    ax.annotate(f"{ys[-1]:.0f}%", (levels[-1], ys[-1]), xytext=(8, -3), textcoords="offset points",
                color=INK, fontsize=9)
ax.set_xscale("log", base=2)
ax.set_xticks(levels, [str(c) for c in levels])
ax.minorticks_off()
ax.set_xlim(6.5, 175)
ax.set_ylim(0, 108)
ax.set_xlabel("Concurrent sessions (closed loop)", color=INK2, fontsize=10)
ax.set_ylabel("Peak KV cache usage (%)", color=INK2, fontsize=10)
ax.set_title("Peak KV cache usage vs. concurrency — Muse-Glimmer-30B, 2x RTX PRO 6000",
             color=INK, fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0, 0.93))
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
