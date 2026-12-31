"""Generate the public plot from score.py output with matplotlib 3.10."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

summary = json.loads(Path("summary.json").read_text())
data = {key: summary[key] for key in ["MMLU-Pro", "HumanEval"]}
data["Imports restored*"] = summary["HumanEval with imports"]
navy, gray, teal, bg, line = "#132943", "#465E74", "#007769", "#F5F8FA", "#CAD5DE"
fig = plt.figure(figsize=(16, 10), dpi=110, facecolor=bg)


def text(x, y, txt, sz=15, color=navy, bold=False, align="left"):
    fig.text(
        x,
        y,
        txt,
        fontsize=sz,
        color=color,
        va="center",
        ha=align,
        weight="bold" if bold else "normal",
    )


def rule(y):
    fig.add_artist(plt.Line2D([0.048, 0.952], [y, y], color=line, lw=1))


text(
    0.05,
    0.936,
    "atomic-engine     /     ROUTING QUALITY     •     PAIRED EVALUATION",
    14,
    teal,
    True,
)
text(0.05, 0.851, "DeepSeek V4.1 Flash 1214    /    MICRO B40 vs Full", 31, navy, True)
text(
    0.05,
    0.776,
    "GSQ-RCO IQ2_XXS   ·   DSpark   ·   1,164 distinct tasks   ·   Greedy decoding   ·   Same weights and prompts",
    16,
    gray,
)
rule(0.721)
for x, name in [(0.05, "Test"), (0.241, "Full (6)"), (0.342, "B40"), (0.443, "Lost / gained")]:
    text(x, 0.666, name, 15, gray, True)
text(0.765, 0.666, "B40 minus Full, percentage points", 15, gray, True, "center")
ax = fig.add_axes([0.59, 0.288, 0.35, 0.339], facecolor=bg)
bound = max(abs(n) for v in data.values() for n in v["paired_bootstrap_95_pp"])
limit = max(4, math.ceil(bound * 1.45))
ax.set(xlim=(-limit, limit), ylim=(-0.5, 2.5), yticks=[])
ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, symmetric=True))
ax.tick_params(axis="x", length=0, pad=8, colors=gray, labelsize=13)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(axis="x", color=line, linewidth=0.9)
ax.axvline(0, color=gray, lw=1.6)
for i, (test, s) in enumerate(data.items()):
    y = 0.5705 - i * 0.113
    text(0.05, y + 0.015, test, 17 if i < 2 else 15, navy, True)
    text(0.05, y - 0.026, ["Direct choice", "Python pass@1", "Same code samples"][i], 13, gray)
    for x, mode in [(0.241, "full"), (0.342, "b40")]:
        text(x, y + 0.015, f"{s[mode]['accuracy']:.1f}%", 18, teal if mode == "b40" else navy, True)
        text(x, y - 0.026, f"{s[mode]['correct']} / {s['n']}", 13, gray)
    text(0.443, y, f"{s['losses']} / {s['gains']}", 18, navy, True)
    lo, hi = s["paired_bootstrap_95_pp"]
    d = s["delta_pp"]
    ax.errorbar(
        d, 2 - i, xerr=[[d - lo], [hi - d]], fmt="o", ms=10, capsize=6, lw=3, capthick=2, color=teal
    )
    ax.text(
        (lo + hi) / 2,
        2.24 - i,
        f"{d:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
        ha="center",
        fontsize=14,
        weight="bold",
        color=teal,
        bbox=dict(facecolor=bg, edgecolor="none", pad=1),
    )
rule(0.235)
text(
    0.05,
    0.195,
    "* Diagnostic only. Restoring omitted imports from the prompts fixed 14 Full answers and 5 B40 answers.",
    15,
    navy,
    True,
)
text(
    0.05,
    0.146,
    "Lost / gained counts changes in correctness from Full to B40. Bars show 95% paired bootstrap intervals.",
    14,
    gray,
)
text(
    0.05,
    0.10,
    "71–72 questions per MMLU-Pro subject and 164 HumanEval tasks. Zero-shot, thinking off, 8 / 1,024 output tokens.",
    14,
    gray,
)
text(
    0.05,
    0.055,
    "Linux CUDA 13   ·   RTX PRO 6000 Blackwell 96 GB   ·   Ryzen 9 9950X   ·   8,192 context   ·   1e14e329f   ·   Dynamic cache off",
    13,
    gray,
)
fig.savefig("quality.png")
