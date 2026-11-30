"""Risk-coverage metrics for actuation.

Per window: ``accept`` (authority granted) and ``pred`` (actuated intent).

- availability a = P(accept)
- unsafe actuation rate u = P(accept and pred != true intent), per window
- selective risk r = u / a

Curve construction. Each threshold gives one achievable point (a_p, u_p).
Randomly withholding a fraction of granted windows reaches any lower
availability a <= a_p at unsafe rate u_p * a / a_p, so

    U(a) = min over points with a_p >= a of u_p * a / a_p      (a <= max a_p)

and above the highest point the curve is completed by randomly granting
withheld windows (linear mix toward (1, error of the method's own
prediction on every window)). AURC is the integral of the selective risk
U(a) / a over a in [0, 1] (Geifman et al. 2019 definition, evaluated on a
1001-point grid). Unsafe rate at fixed availability reads U(a).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

A_GRID = np.linspace(0.0, 1.0, 1001)


def curve_points(acc: NDArray[np.bool_], wrong: NDArray[np.bool_]) -> tuple[NDArray, NDArray]:
    """acc, wrong: [H, N] -> availability [H], unsafe [H]."""
    a = acc.mean(-1)
    u = (acc & wrong).mean(-1)
    return a, u


def envelope(a_pts: NDArray, u_pts: NDArray, err_all: float, grid: NDArray = A_GRID) -> NDArray:
    """U(a) on ``grid`` from achievable points (see module docstring)."""
    a_pts = np.asarray(a_pts, float)
    u_pts = np.asarray(u_pts, float)
    keep = a_pts > 0
    a_pts, u_pts = a_pts[keep], u_pts[keep]
    U = np.empty_like(grid)
    if a_pts.size == 0:
        a_max, u_max = 0.0, 0.0
    else:
        order = np.argsort(-a_pts)
        a_s, r_s = a_pts[order], (u_pts / a_pts)[order]
        best_r = np.minimum.accumulate(r_s)  # min selective risk among points with a_p >= a_s[i]
        a_max = a_s[0]
        u_max = float(u_pts[order][0])
    for i, a in enumerate(grid):
        if a <= a_max and a_pts.size:
            # smallest selective risk among points with availability >= a
            j = np.searchsorted(-a_s, -a, side="right") - 1
            U[i] = best_r[j] * a
        else:
            lam = 0.0 if a_max >= 1.0 else (a - a_max) / (1.0 - a_max)
            U[i] = (1 - lam) * u_max + lam * err_all
    return U


def summarize_curve(U: NDArray, grid: NDArray = A_GRID) -> dict[str, float]:
    sel = np.divide(U, grid, out=np.zeros_like(U), where=grid > 0)
    sel[0] = sel[1]
    aurc = float(np.trapezoid(sel, grid)) if hasattr(np, "trapezoid") else float(np.trapz(sel, grid))
    out = {"aurc": aurc}
    for a in (0.5, 0.7, 0.9):
        out[f"unsafe_at_{int(a * 100)}"] = float(np.interp(a, grid, U))
        out[f"selrisk_at_{int(a * 100)}"] = float(np.interp(a, grid, U) / a)
    return out


def halt_latency(acc: NDArray[np.bool_], post: NDArray[np.bool_], trial: NDArray, t_end: NDArray,
                 onset_s: float) -> NDArray[np.float64]:
    """Per trial: seconds from onset to the end of the first post-onset halted window (inf if none)."""
    out = []
    for tr in np.unique(trial):
        sel = (trial == tr) & post
        if not sel.any():
            continue
        halted = ~acc[sel]
        times = t_end[sel]
        out.append(float(times[np.argmax(halted)] - onset_s) if halted.any() else np.inf)
    return np.asarray(out)
