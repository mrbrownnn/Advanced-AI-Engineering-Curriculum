"""Conditional cost, switching thresholds and dominance (Lessons 24.5 and 24.6). You write this file.

Goodput is successful requests per second per replica. Prices are per replica-hour.
"""
from __future__ import annotations


def replicas(target_rps: float, goodput: float) -> int:
    """Whole replicas that serve target_rps. Raise ValueError if goodput is not positive."""
    raise NotImplementedError("HINT: a fraction of a replica cannot be bought.")


def cost_per_million(target_rps: float, goodput: float, price: float) -> float:
    """Cost per million successful requests at whole replicas."""
    raise NotImplementedError("HINT: you pay for replicas, and you serve target_rps.")


def goodput_needed(goodput_a: float, price_a: float, price_b: float) -> float:
    """Goodput at which B costs the same as A per success, with fractional replicas."""
    raise NotImplementedError("HINT: set price over goodput equal on both sides.")


def switching_point(xs: list[float], goodputs: list[float], needed: float) -> float | None:
    """Smallest x where goodput reaches `needed`, by straight lines between the measured points.

    xs ascend. Return None if no measured point reaches it. Return xs[0] if the first point
    already does. Never extrapolate.
    """
    raise NotImplementedError("HINT: outside the measured range you know nothing.")


def dominates(a: dict, b: dict, margins: dict[str, float]) -> bool:
    """Lesson 24.6: A dominates B if A passes every gate, is no worse on every objective, and is better by
    at least the margin on one or more.

    a and b: {"passes": bool, <objective>: value}, lower is better. margins has one entry per objective.
    """
    raise NotImplementedError("HINT: a candidate that fails the gate dominates nobody.")
