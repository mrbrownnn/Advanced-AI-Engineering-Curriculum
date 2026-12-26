"""Fleet metrics. You write goodput and p99; the rest is provided."""
from __future__ import annotations

import math


def goodput(jobs, ttft_slo_s: float, tpot_slo_s: float, window_s: float) -> float:
    """Requests per second that met BOTH limits (<=). window_s is the arrival window.

    A job that never finished (finish_s is None) is a failure, not a missing sample.
    """
    raise NotImplementedError(
        "HINT: one numerator with both conditions. Which denominator does not depend on "
        "the policy?")


def p99(values) -> float:
    """Nearest-rank 99th percentile: the smallest value with at least 99% of values <= it."""
    raise NotImplementedError("HINT: the rank is a ceiling and starts at 1.")


def load_share(jobs, replicas: int) -> list[float]:
    """Share of jobs whose first placement was replica i."""
    n = [0] * replicas
    for j in jobs:
        if j.replicas:
            n[j.replicas[0]] += 1
    return [x / len(jobs) for x in n]


def hit_rate(jobs) -> float:
    return sum(j.cached for j in jobs) / len(jobs)


def tokens_in_window(prefill_log, start_s: float, end_s: float) -> float:
    """Prefilled tokens inside a time window. A prefill that crosses an edge counts in part."""
    total = 0.0
    for _, a, b, tokens in prefill_log:
        total += tokens * max(0.0, min(b, end_s) - max(a, start_s)) / (b - a)
    return total
