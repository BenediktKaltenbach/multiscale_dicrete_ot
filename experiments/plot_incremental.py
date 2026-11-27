"""Figure incremental_shield: left, total time with full and with incremental shielding per problem (markers per
run, bar at the mean); right, shield time per round at level 0 for the largest clustered problem.
Reads results/incremental/runs.json.

python experiments/plot_incremental.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis_style import BLUE, KINDS, ORANGE, TEXT_WIDTH, save, style

RESULTS = Path(__file__).parent / "results" / "incremental"
VARIANTS = {"A": dict(color=BLUE, marker="o", label="full shield"),
            "B": dict(color=ORANGE, marker="s", label="incremental shield")}


def main():
    stored = json.loads((RESULTS / "runs.json").read_text(encoding="utf-8"))
    problems = sorted(stored, key=lambda name: (int(name.split("_")[1]), KINDS.index(name.split("_")[0])))
    style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.42 * TEXT_WIDTH), layout="constrained",
                                      width_ratios=(2, 1))
    for position, name in enumerate(problems):
        for offset, (variant, look) in zip((-0.17, 0.17), VARIANTS.items()):
            totals = [run["total"] for run in stored[name] if run["variant"] == variant]
            left.scatter(np.full(len(totals), position + offset), totals, s=11, marker=look["marker"], lw=0.9,
                         facecolor=look["color"] if look["marker"] == "o" else "white", edgecolor=look["color"],
                         zorder=3)
            if totals:
                left.plot([position + offset - 0.12, position + offset + 0.12], [np.mean(totals)] * 2,
                          color=look["color"], lw=1.2)
    left.set_xticks(range(len(problems)), [f"{name.split('_')[0]}\n{name.split('_')[1]}" for name in problems])
    left.tick_params(axis="x", length=0, labelsize=6.5)
    left.set_yscale("log")
    ticks = [tick for tick in (10, 30, 100, 300, 1000, 3000) if 0.5 * left.get_ylim()[0] <= tick <= 2 * left.get_ylim()[1]]
    left.set_yticks(ticks, [str(tick) for tick in ticks])
    left.minorticks_off()
    left.set_ylabel("total time [s]")
    clustered = [name for name in problems if name.startswith("clustered")][-1]
    for variant, look in VARIANTS.items():
        run = next(run for run in stored[clustered] if run["variant"] == variant)
        times = run["level 0 shield per round"]
        right.plot(np.arange(1, len(times) + 1), times, color=look["color"], lw=1.0, marker=look["marker"],
                   markersize=2.5, mfc="white" if look["marker"] != "o" else look["color"])
    right.set_yscale("log")
    right.set_xlabel("round at level 0")
    right.set_ylabel("shield time [s]")
    right.set_title(f"clustered, $n = {clustered.split('_')[1]}$", fontsize=9)
    handles = [plt.Line2D([], [], color=look["color"], marker=look["marker"], lw=0, markersize=4,
                          markerfacecolor=look["color"] if look["marker"] == "o" else "white", label=look["label"])
               for look in VARIANTS.values()]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    save(fig, RESULTS, "incremental_shield")


if __name__ == "__main__":
    main()
