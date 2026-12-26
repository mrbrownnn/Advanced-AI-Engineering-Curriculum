"""Turn per-request records into route metrics (Lesson 10.6). Reference.

Record is defined in fixtures/service.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Metrics:
    quality: float            # share of ALL requests that are correct; timeouts count as wrong
    p95_s: float              # nearest-rank p95 of latency over ALL requests, timeouts included
    cost_usd: float           # mean cost over ALL requests
    stale_rate: float         # share of all requests answered from a stale version
    access_violations: int    # requests that used at least one unauthorized passage


def check_matched(runs: dict[str, dict]) -> None:
    keys = sorted({k for run in runs.values() for k in run})
    first = next(iter(runs.values()), {})
    bad = [k for k in keys if any(k not in run or k not in first or run[k] != first[k] for run in runs.values())]
    if bad:
        raise ValueError(f"unmatched comparison: {', '.join(bad)}")


def summarize(records: list) -> Metrics:
    if not records:
        raise ValueError("no records")
    n = len(records)
    latency = sorted(r.latency_s for r in records)
    return Metrics(quality=sum(r.correct for r in records) / n,
                   p95_s=latency[-(-95 * n // 100) - 1],
                   cost_usd=sum(r.cost_usd for r in records) / n,
                   stale_rate=sum(r.stale for r in records) / n,
                   access_violations=sum(r.unauthorized > 0 for r in records))


def slo_goodput(records: list, slo_s: float, duration_s: float) -> float:
    return sum(r.correct and not r.stale and not r.unauthorized and not r.timed_out and r.latency_s <= slo_s
               for r in records) / duration_s


def paired_difference(a: list[bool], b: list[bool]) -> tuple[float, float]:
    n = len(a)
    if n != len(b) or n < 2:
        raise ValueError("need the same questions on both routes, n >= 2")
    d = [int(y) - int(x) for x, y in zip(a, b)]
    mean = sum(d) / n
    return mean, math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
