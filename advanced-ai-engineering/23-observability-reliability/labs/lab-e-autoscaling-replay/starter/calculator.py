"""Replica recommendations and the transient-capacity arithmetic of Lesson 23.7."""
from __future__ import annotations

import math


def hpa_recommend(sample, target: float, tol_down: float = 0.1, tol_up: float = 0.1) -> int:
    """Recommendation for a custom per-pod metric, before any controller policy.

    sample: one value per current pod, None where there is no metric (loading or lost).
    - No measured pod: keep len(sample).
    - r = mean(measured) / target. Inside [1 - tol_down, 1 + tol_up] (inclusive): keep
      len(sample).
    - No pod missing: ceil(N_measured * r).
    - Pods missing: recompute over ALL pods, filling a missing pod with 0 when r > 1, or
      with `target` when r < 1. (The scale-down fill is this simulator's choice for a
      custom metric; the module README states only the resource-utilization rule.)
      If the new ratio is inside the band or points the other way, keep len(sample);
      otherwise ceil(len(sample) * new ratio).
    Raise ValueError if target <= 0.
    """
    raise NotImplementedError("HINT: follow the bullets in order; missing pods damp a change, they never amplify it")


class KpaState:
    """Stable/panic recommendation with panic retention (scale-rate limits left out).

    step(t, stable_avg, panic_avg, ready) -> desired pods, where the averages are aggregate
    concurrency over each window:
      stable = ceil(stable_avg / target), panic = ceil(panic_avg / target)
      Over threshold when panic / max(ready, 1) >= panic_threshold. Each over-threshold
      step starts or refreshes panic. Panic ends after stable_window_s without one.
      In panic return max(retained panic maximum, panic),
      and retain it. Outside panic return stable, and forget the maximum.
    """

    def __init__(self, target: float, stable_window_s: int = 60, panic_threshold: float = 2.0):
        raise NotImplementedError("HINT: remember target, window, threshold, and the panic state")

    def step(self, t: int, stable_avg: float, panic_avg: float, ready: int) -> int:
        raise NotImplementedError("HINT: two desired counts, then decide which mode you are in")


def time_to_capacity(detect_s: float, decide_s: float, startup_s: float) -> float:
    """Sum of non-overlapping phases."""
    raise NotImplementedError("HINT: one path, no overlap")


def backlog(arrival_rate: float, service_rate: float, duration_s: float) -> float:
    """Fluid backlog after duration_s from an empty queue, no drops. 0 if no excess."""
    raise NotImplementedError("HINT: only the excess rate builds a queue")


def drain_time(queued: float, arrival_rate: float, new_service_rate: float) -> float:
    """Seconds to clear `queued` requests. Raise ValueError if the new rate does not exceed
    the arrival rate: the queue never drains."""
    raise NotImplementedError("HINT: only spare capacity drains")
