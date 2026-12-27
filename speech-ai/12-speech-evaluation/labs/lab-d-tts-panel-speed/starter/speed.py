"""Throughput and latency (Lesson 12.7). You write the bodies. Times are seconds."""
from __future__ import annotations

import math


def rtfx(audio_s: float, processing_s: float) -> float:
    """Audio duration over processing time: 40 means 40 times faster than real time."""
    raise NotImplementedError("HINT: higher is faster.")


def nearest_rank(values, q: float) -> float:
    """The value at rank ceil(q * n) of the sorted values, counted from 1, for 0 < q <= 1."""
    raise NotImplementedError("HINT: no interpolation. For n = 20 and q = 0.95 the rank is 19.")


def can_estimate(q: float, n: int, beyond: int = 10) -> bool:
    """This lab's rule: report a percentile only if at least `beyond` requests lie above it,
    that is n * (1 - q) >= beyond. p99 therefore needs 1,000 requests."""
    raise NotImplementedError("HINT: how many requests are slower than p99 if n = 20?")


def latency_summary(latencies, quantiles=(0.5, 0.95, 0.99)) -> dict:
    """Summary of one load test. A timed-out request is None in `latencies`.

    Returns {"n": all requests, "timeouts": count, "p50": ..., "p95": ..., "p99": ...}. A timed-out
    request counts as slower than every completed one: a percentile that lands on it is math.inf.
    A percentile that can_estimate() refuses is None.
    """
    raise NotImplementedError("HINT: what does dropping the timeouts do to p99?")


def session_exposure(q: float, turns: int) -> float:
    """Probability that a session of independent turns has at least one turn slower than the q-quantile."""
    raise NotImplementedError("HINT: compute the chance that no turn is slow.")
