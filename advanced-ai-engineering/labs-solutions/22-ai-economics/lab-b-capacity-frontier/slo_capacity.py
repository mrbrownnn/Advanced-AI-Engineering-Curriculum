"""Sustainable rate of one replica under a latency SLO."""
from __future__ import annotations

import math


def p95(values: list[float]) -> float:
    if not values:
        raise ValueError("no samples")
    ordered = sorted(values)
    return ordered[math.ceil(95 * len(ordered) / 100) - 1]


def sustainable_rate(latencies_at, slo_p95_s: float, lo: float = 0.05,
                     hi: float = 10.0, tol: float = 0.01) -> float:
    if p95(latencies_at(lo)) > slo_p95_s:
        return 0.0
    if p95(latencies_at(hi)) <= slo_p95_s:
        return hi
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if p95(latencies_at(mid)) <= slo_p95_s:
            lo = mid
        else:
            hi = mid
    return lo
