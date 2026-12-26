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
    if target <= 0:
        raise ValueError("target must be positive")
    n = len(sample)
    measured = [v for v in sample if v is not None]
    if not measured:
        return n
    ratio = sum(measured) / len(measured) / target
    if _in_band(ratio, tol_down, tol_up):
        return n
    if len(measured) == n:
        return math.ceil(n * ratio - 1e-9)
    fill = 0.0 if ratio > 1 else target
    again = sum(fill if v is None else v for v in sample) / n / target
    if _in_band(again, tol_down, tol_up) or (again > 1) != (ratio > 1):
        return n
    return math.ceil(n * again - 1e-9)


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
        self.target, self.window, self.threshold = target, stable_window_s, panic_threshold
        self.panic_since = None
        self.panic_max = 0

    def step(self, t: int, stable_avg: float, panic_avg: float, ready: int) -> int:
        stable = math.ceil(stable_avg / self.target - 1e-9)
        panic = math.ceil(panic_avg / self.target - 1e-9)
        if panic / max(ready, 1) >= self.threshold:
            self.panic_since = t
        elif self.panic_since is not None and t - self.panic_since >= self.window:
            self.panic_since = None
        if self.panic_since is None:
            self.panic_max = 0
            return stable
        self.panic_max = max(self.panic_max, panic)
        return self.panic_max


def time_to_capacity(detect_s: float, decide_s: float, startup_s: float) -> float:
    """Sum of non-overlapping phases."""
    return detect_s + decide_s + startup_s


def backlog(arrival_rate: float, service_rate: float, duration_s: float) -> float:
    """Fluid backlog after duration_s from an empty queue, no drops. 0 if no excess."""
    return max(0.0, arrival_rate - service_rate) * duration_s


def drain_time(queued: float, arrival_rate: float, new_service_rate: float) -> float:
    """Seconds to clear `queued` requests. Raise ValueError if the new rate does not exceed
    the arrival rate: the queue never drains."""
    if new_service_rate <= arrival_rate:
        raise ValueError("queue never drains")
    return queued / (new_service_rate - arrival_rate)


def _in_band(r, down, up):
    return 1 - down - 1e-9 <= r <= 1 + up + 1e-9
