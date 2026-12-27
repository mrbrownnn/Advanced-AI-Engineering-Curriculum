"""Reference: pairs, straightness and the cost ledger (Lesson GM5.4)."""
from __future__ import annotations

import math

from solvers import euler, time_grid


def generate_pairs(v, z0, steps: int):
    return z0, euler(v, z0, time_grid(steps))[-1]


def straightness(v, z0, steps: int = 32) -> float:
    grid = time_grid(steps)
    path = euler(v, z0, grid)
    chord = path[-1] - z0
    total = 0.0
    for x, t, t_next in zip(path, grid, grid[1:]):
        total += (t_next - t) * float(((chord - v(x, t)) ** 2).sum(dim=1).mean())
    return total


def forward_equivalents(pairs: int, nfe_per_pair: int, train_steps: int, batch: int, step_cost: float = 3.0) -> float:
    return pairs * nfe_per_pair + train_steps * batch * step_cost


def cheapest_nfe(curve: dict[int, float], limit: float) -> int | None:
    good = [nfe for nfe, distance in curve.items() if distance <= limit]
    return min(good) if good else None


def break_even_samples(one_time: float, nfe_before: int, nfe_after: int) -> int | None:
    saved = nfe_before - nfe_after
    return math.ceil(one_time / saved) if saved > 0 else None
