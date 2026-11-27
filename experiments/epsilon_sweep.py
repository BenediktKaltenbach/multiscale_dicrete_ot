"""Multiquadratic cost c = sqrt(epsilon^2 + |x - y|^2) (or, with family quartic, the centred cost
-<x', y'> - epsilon^2 |x'|^2 |y'|^2) for a sweep of epsilon against the squared Euclidean cost on the same problems (default n = 4096, three point kinds, seeds 0-2). Per run: total time, and at level 0 the
rounds, |N| per point (first, largest, last), solve and shield time; the global dual violation. Power status is
recorded before each run. Writes results/epsilon_sweep/runs.json after every run; a restart skips stored runs.

python experiments/epsilon_sweep.py [n, default 4096] [epsilons, comma separated] [family: multiquadratic | quartic]
"""
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from msot.cost import InnerProductPerturbation, Multiquadratic, SquaredEuclidean
from msot.hierarchy import build_pair
from msot.multiscale import solve_multiscale
from msot.problems import make_problem
from msot.solvers.cplex import Cplex
from msot.verify import dual_violation

KINDS = ("grid", "uniform", "clustered")
SEEDS = (0, 1, 2)
EPSILONS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
RESULTS = Path(__file__).parent / "results" / "epsilon_sweep"


def on_mains():
    status = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                            capture_output=True, text=True).stdout.strip()
    return status == "2"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    epsilons = tuple(float(value) for value in sys.argv[2].split(",")) if len(sys.argv) > 2 else EPSILONS
    family = sys.argv[3] if len(sys.argv) > 3 else "multiquadratic"
    make_cost = Multiquadratic if family == "multiquadratic" else InnerProductPerturbation.quartic
    prefix = "" if family == "multiquadratic" else f"{family}_"
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "runs.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for seed in SEEDS:
        for kind in KINDS:
            X, mu, Y, nu = make_problem(n, kind, np.random.default_rng(seed))
            HX, HY = build_pair(X, mu, Y, nu)
            for epsilon in (None,) + epsilons:
                name = f"{kind}_{n}_{seed}_{'squared' if epsilon is None else prefix + str(epsilon)}"
                if name in stored:
                    continue
                cost = SquaredEuclidean() if epsilon is None else make_cost(epsilon)
                mains = on_mains()
                began = perf_counter()
                pi, alpha, beta, info = solve_multiscale(HX, HY, cost, Cplex())
                total = perf_counter() - began
                history = info[-1]["history"]
                N = [round_["N"] / n for round_ in history]
                stored[name] = {"kind": kind, "n": n, "seed": seed, "family": None if epsilon is None else family,
                                "epsilon": epsilon, "mains": mains,
                                "total": total, "rounds": len(history), "N first": N[0], "N max": max(N),
                                "N last": N[-1], "solve": sum(round_["time_solve"] for round_ in history),
                                "shield": sum(round_["time_shield"] for round_ in history),
                                "rounds per level": [len(level["history"]) for level in info],
                                "C": float(pi.data @ cost.c(X[pi.row], Y[pi.col])),
                                "dual violation": float(dual_violation(alpha, beta, X, Y, cost))}
                path.write_text(json.dumps(stored, indent=1), encoding="utf-8")
                print(f"{name}: total {total:.1f} s, rounds {len(history)}, N per point {N[0]:.1f} / {max(N):.1f} / "
                      f"{N[-1]:.1f}, mains {mains}", flush=True)


if __name__ == "__main__":
    main()
