"""Canary sizing and migration schedule (Lessons 17.5-17.6)."""
from __future__ import annotations

import math

from scipy.stats import norm


def n_per_arm(p1: float, p2: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Graded outcomes per arm for equal allocation, rounded up. p1 control success,
    p2 canary success. Uses unrounded normal quantiles. p1 == p2 raises ValueError.
    """
    return n_canary(p1, p2, 1.0, alpha, power)


def n_canary(p1: float, p2: float, r: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Canary outcomes needed when control supplies r times as many, rounded up."""
    if p1 == p2 or r <= 0:
        raise ValueError("need a non-zero planning drop and a positive ratio")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return math.ceil(z ** 2 * (p2 * (1 - p2) + p1 * (1 - p1) / r) / (p1 - p2) ** 2)


def graded_rate(traffic_rps: float, arm_fraction: float, graded_fraction: float) -> float:
    """Graded outcomes per second in one arm."""
    return traffic_rps * arm_fraction * graded_fraction


def duration_s(n_canary_arm: int, canary_rate: float, n_control_arm: int,
               control_rate: float) -> float:
    """Seconds until BOTH arms have their counts."""
    return max(n_canary_arm / canary_rate, n_control_arm / control_rate)


def design_effect(m: int, icc: float) -> float:
    """1 + (m - 1) * icc for equal sessions of m requests."""
    return 1 + (m - 1) * icc


def latest_safe_start(retire_day: float, durations: list[float]) -> float:
    """Days after notice by which work must start. Negative means already too late."""
    return retire_day - sum(durations)
