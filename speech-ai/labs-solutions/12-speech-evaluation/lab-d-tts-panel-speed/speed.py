"""Throughput and latency (Lesson 12.7). You write the bodies. Times are seconds."""
from __future__ import annotations

import math


def rtfx(audio_s: float, processing_s: float) -> float:
    """Audio duration over processing time: 40 means 40 times faster than real time."""
    return audio_s / processing_s


def nearest_rank(values, q: float) -> float:
    """The value at rank ceil(q * n) of the sorted values, counted from 1, for 0 < q <= 1."""
    v = sorted(values)
    return v[max(1, math.ceil(round(q * len(v), 9))) - 1]


def can_estimate(q: float, n: int, beyond: int = 10) -> bool:
    """This lab's rule: report a percentile only if at least `beyond` requests lie above it,
    that is n * (1 - q) >= beyond. p99 therefore needs 1,000 requests."""
    return n * (1 - q) >= beyond - 1e-9


def latency_summary(latencies, quantiles=(0.5, 0.95, 0.99)) -> dict:
    """Summary of one load test. A timed-out request is None in `latencies`.

    Returns {"n": all requests, "timeouts": count, "p50": ..., "p95": ..., "p99": ...}. A timed-out
    request counts as slower than every completed one: a percentile that lands on it is math.inf.
    A percentile that can_estimate() refuses is None.
    """
    v = [math.inf if x is None else x for x in latencies]
    out = {"n": len(v), "timeouts": sum(x is None for x in latencies)}
    for q in quantiles:
        out[f"p{round(100 * q)}"] = nearest_rank(v, q) if can_estimate(q, len(v)) else None
    return out


def session_exposure(q: float, turns: int) -> float:
    """Probability that a session of independent turns has at least one turn slower than the q-quantile."""
    return 1 - q ** turns
