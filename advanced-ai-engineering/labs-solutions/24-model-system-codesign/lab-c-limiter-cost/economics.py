"""Reference: conditional cost, switching thresholds and dominance (Lessons 24.5 and 24.6)."""
from __future__ import annotations

import math


def replicas(target_rps: float, goodput: float) -> int:
    if not goodput > 0:
        raise ValueError("no goodput: no number of replicas serves this load")
    return math.ceil(target_rps / goodput)


def cost_per_million(target_rps: float, goodput: float, price: float) -> float:
    return replicas(target_rps, goodput) * price / (3600 * target_rps) * 1e6


def goodput_needed(goodput_a: float, price_a: float, price_b: float) -> float:
    return goodput_a * price_b / price_a


def switching_point(xs: list[float], goodputs: list[float], needed: float) -> float | None:
    if goodputs[0] >= needed:
        return xs[0]
    for x0, x1, g0, g1 in zip(xs, xs[1:], goodputs, goodputs[1:]):
        if g1 >= needed:
            return x0 + (needed - g0) * (x1 - x0) / (g1 - g0)
    return None


def dominates(a: dict, b: dict, margins: dict[str, float]) -> bool:
    return (a["passes"] and all(a[k] <= b[k] for k in margins)
            and any(b[k] - a[k] >= m for k, m in margins.items()))
