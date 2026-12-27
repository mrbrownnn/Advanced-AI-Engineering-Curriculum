"""Timing contract arithmetic (Lesson WM5.1). Seconds, metres, Hz. You write the TODOs."""
from __future__ import annotations


def command_age(sense_s: float, infer_s: float, queue_s: float, act_s: float) -> float:
    """Age of a command when the actuator applies it."""
    raise NotImplementedError("HINT: the clock starts at capture and stops at the motor.")


def last_action_age(first_age_s: float, chunk_len: int, action_hz: float) -> float:
    """Age of the last action of a chunk when the first one is applied at first_age_s."""
    raise NotImplementedError("HINT: how many action periods separate the first and the last action?")


def coverage_margin(chunk_len: int, action_hz: float, sense_s: float, infer_s: float) -> float:
    """Seconds to spare when the next inference overlaps this chunk. Negative: not covered."""
    raise NotImplementedError("HINT: solve the chunk coverage condition for m.")


def largest_chunk(error_budget_m: float, speed: float, first_age_s: float, action_hz: float) -> int:
    """Largest chunk length whose last action has error speed * age <= error_budget_m.

    speed > 0. Return 0 when even a chunk of one action misses the budget. An action
    that lands exactly on the budget is allowed (guard against float rounding).
    """
    raise NotImplementedError("HINT: turn the error budget into an age budget first.")
