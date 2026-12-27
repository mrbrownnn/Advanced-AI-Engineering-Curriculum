"""Speed limits and the watchdog limit, derived from stopping distance (Lesson WM5.3)."""
from __future__ import annotations

import math


def stopping_distance(v: float, t_r: float, a_max: float) -> float:
    return v * t_r + v * v / (2 * a_max)


def separation(v: float, t_r: float, a_max: float, v_h: float) -> float:
    return stopping_distance(v, t_r, a_max) + v_h * (t_r + v / a_max)


def speed_limit(t_r: float, a_max: float, detect: float, margin: float, v_h: float = 0.0) -> float:
    room = detect - margin - v_h * t_r
    if room <= 0:
        return 0.0
    b = t_r + v_h / a_max
    return a_max * (-b + math.sqrt(b * b + 2 * room / a_max))


def watchdog_limit(v: float, a_max: float, detect: float, margin: float, other_delays: float) -> float:
    spare = detect - margin - v * v / (2 * a_max)
    return max(0.0, spare / v - other_delays)
