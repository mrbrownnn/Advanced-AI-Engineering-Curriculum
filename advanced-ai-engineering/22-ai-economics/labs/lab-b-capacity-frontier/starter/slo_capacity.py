"""Sustainable rate of one replica under a latency SLO (Lesson 22.2, mu)."""
from __future__ import annotations


def p95(values: list[float]) -> float:
    """Nearest-rank P95: the ceil(0.95 n)-th smallest value. ValueError if empty."""
    raise NotImplementedError("HINT: nearest rank is an element of the sample, never an interpolation")


def sustainable_rate(latencies_at, slo_p95_s: float, lo: float = 0.05,
                     hi: float = 10.0, tol: float = 0.01) -> float:
    """Highest arrival rate (tasks/s) whose P95 latency is within the SLO.

    latencies_at(rate) returns a list of latencies; P95 is non-decreasing in rate.
    Return 0.0 if even `lo` violates the SLO and `hi` if `hi` meets it. Otherwise
    return a rate that MEETS the SLO and is within `tol` of the boundary.
    """
    raise NotImplementedError("HINT: search for the boundary; which end of the bracket is safe?")
