"""Figure epsilon_sweep (or epsilon_sweep_quartic): rounds at level 0, total time and |N| per point after the last
round of level 0 against epsilon, one line per point kind (mean of the seeds, markers per seed); dashed: the
squared Euclidean cost on the same problems. Grid points are left out (many near-equal couplings make their
round counts erratic; still in runs.json). Reads results/epsilon_sweep/runs.json.

python experiments/plot_epsilon_sweep.py [family: multiquadratic | quartic] [n, default 4096]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis_style import KIND_COLOURS, KINDS, TEXT_WIDTH, save, style

RESULTS = Path(__file__).parent / "results" / "epsilon_sweep"
SHOWN = tuple(kind for kind in KINDS if kind != "grid")
PANELS = (("rounds", "rounds at level 0", False), ("total", "total time [s]", False),
          ("N last", r"$|N|$ per point, last round", False))
LABELS = {"multiquadratic": r"$c = \sqrt{\varepsilon^2 + |x - y|^2}$",
          "quartic": r"$c = -\langle x', y' \rangle - \varepsilon^2 |x'|^2 |y'|^2$"}


def main():
    family = sys.argv[1] if len(sys.argv) > 1 else "multiquadratic"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    runs = [run for run in json.loads((RESULTS / "runs.json").read_text(encoding="utf-8")).values() if run["n"] == n]
    style()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(TEXT_WIDTH, 0.36 * TEXT_WIDTH), layout="constrained")
    for axis, (field, label, logarithmic) in zip(axes, PANELS):
        for kind in SHOWN:
            colour = KIND_COLOURS[kind]
            own = [run for run in runs if run["kind"] == kind and run.get("family") == family]
            epsilons = np.array(sorted({run["epsilon"] for run in own}))
            if len(epsilons) == 0:
                continue
            values = [[run[field] for run in own if run["epsilon"] == epsilon] for epsilon in epsilons]
            for epsilon, group in zip(epsilons, values):
                axis.scatter(np.full(len(group), epsilon), group, s=6, color=colour, alpha=0.5, lw=0)
            axis.plot(epsilons, [np.mean(group) for group in values], color=colour, lw=1.0, marker="o",
                      markersize=2.5, label=kind)
            baseline = [run[field] for run in runs if run["kind"] == kind and run["epsilon"] is None]
            if baseline:
                axis.axhline(np.mean(baseline), color=colour, lw=0.8, ls="--")
        axis.set_xscale("log")
        ticks = sorted({run["epsilon"] for run in runs if run.get("family") == family})
        if len(ticks) > 4:
            ticks = [tick for tick in (0.01, 0.1, 1, 10) if ticks[0] <= tick <= ticks[-1]]
        axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axis.minorticks_off()
        if logarithmic:
            axis.set_yscale("log")
        axis.set_ylim(bottom=0)
        axis.set_xlabel(r"$\varepsilon$")
        axis.set_title(label, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="black", lw=0.8, ls="--"))
    labels.append("squared Euclidean")
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    fig.suptitle(f"{LABELS[family]}, $n = {n}$", fontsize=9)
    save(fig, RESULTS, "epsilon_sweep" if family == "multiquadratic" else f"epsilon_sweep_{family}")


if __name__ == "__main__":
    main()
