"""Numerical check of twist and MTW (Loeper's form) for c = -<x', y'> - epsilon^2 |x'|^2 |y'|^2 on [0, 1]^2,
x' = x - centre, centred (centre (1/2, 1/2)) and not centred (centre 0).

Twist: p(y) = -grad_x c(x, y) = y' + 2 epsilon^2 x' |y'|^2 has Jacobian I + 4 epsilon^2 x' y'^T with determinant
1 + 4 epsilon^2 <x', y'>, which must stay positive on the domain (smallest value reported).
MTW (Loeper): in the chart p at x_A, psi(p) = c(x_A, y(p)) - c(x_s, y(p)) is quasiconvex along segments. Random
segments between chart images of points of [0, 1]^2 whose preimages stay in [0, 1]^2; reported: the share of
segments where the interior maximum of psi exceeds both end values by more than 1e-10, and the largest excess.

python experiments/mtw_check_quartic.py
"""
import numpy as np

from msot.cost import InnerProductPerturbation

EPSILONS = (0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0)
CENTRES = {"centred": (0.5, 0.5), "not centred": (0.0, 0.0)}


def chart(xA, y, epsilon):
    return y + 2 * epsilon ** 2 * xA * np.sum(y ** 2, axis=-1, keepdims=True)


def inverse_chart(xA, p, epsilon, steps=50):
    """y' with chart(x_A', y') = p, by Newton from y' = p."""
    y = p.copy()
    for _ in range(steps):
        residual = chart(xA, y, epsilon) - p
        jacobian = np.eye(2) + 4 * epsilon ** 2 * xA[..., :, None] * y[..., None, :]
        y = y - np.linalg.solve(jacobian, residual[..., None])[..., 0]
    return y, np.abs(chart(xA, y, epsilon) - p).max(axis=-1)


def main(segments=4000, steps=41, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, steps)
    for label, centre in CENTRES.items():
        centre = np.asarray(centre)
        for epsilon in EPSILONS:
            cost = InnerProductPerturbation.quartic(epsilon, centre)
            corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) - centre
            determinant = 1 + 4 * epsilon ** 2 * np.min(corners @ corners.T)
            xA, xs, y1, y2 = (rng.random((segments, 2)) for _ in range(4))
            p1, p2 = chart(xA - centre, y1 - centre, epsilon), chart(xA - centre, y2 - centre, epsilon)
            p = p1[:, None] + t[None, :, None] * (p2 - p1)[:, None]
            y, error = inverse_chart(np.repeat((xA - centre)[:, None], steps, axis=1), p, epsilon)
            y = y + centre
            inside = ((y >= 0) & (y <= 1)).all(axis=(1, 2)) & (error.max(axis=1) < 1e-12)
            psi = cost.psi(xA[:, None], xs[:, None], y)
            excess = psi[:, 1:-1].max(axis=1) - np.maximum(psi[:, 0], psi[:, -1])
            excess = excess[inside]
            print(f"{label:12s} epsilon {epsilon:4.1f}: min det {determinant:6.2f}, segments inside {inside.mean():4.0%}, "
                  f"violating {np.mean(excess > 1e-10):5.1%}, largest excess {max(excess.max(), 0):.1e}", flush=True)


if __name__ == "__main__":
    main()
