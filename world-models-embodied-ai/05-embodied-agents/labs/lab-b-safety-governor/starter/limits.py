"""Speed limits and the watchdog limit, derived from stopping distance (Lesson WM5.3).

SI units. You write the TODOs.
"""
from __future__ import annotations


def stopping_distance(v: float, t_r: float, a_max: float) -> float:
    """Distance from detection to standstill, for a stationary obstacle."""
    raise NotImplementedError("HINT: a reaction part and a braking part.")


def separation(v: float, t_r: float, a_max: float, v_h: float) -> float:
    """Distance used up from detection to standstill while a person approaches at v_h."""
    raise NotImplementedError("HINT: for how long does the person keep walking?")


def speed_limit(t_r: float, a_max: float, detect: float, margin: float, v_h: float = 0.0) -> float:
    """Largest v with separation(v, ...) <= detect - margin. 0.0 if no positive speed is safe."""
    raise NotImplementedError("HINT: a quadratic in v. When does its positive root disappear?")


def watchdog_limit(v: float, a_max: float, detect: float, margin: float, other_delays: float) -> float:
    """Largest command age at which a robot at speed v > 0 still stops within detect - margin.

    Stationary obstacle. The robot drives at v until the watchdog fires. `other_delays` is
    the rest of the reaction time (loop period, actuator). Never negative.
    """
    raise NotImplementedError("HINT: take braking off the distance budget, then turn the rest into time.")
