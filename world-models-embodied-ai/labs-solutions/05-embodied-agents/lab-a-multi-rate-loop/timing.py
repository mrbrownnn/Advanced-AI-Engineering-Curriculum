"""Timing contract arithmetic (Lesson WM5.1). Seconds, metres, Hz."""
from __future__ import annotations

import math


def command_age(sense_s: float, infer_s: float, queue_s: float, act_s: float) -> float:
    return sense_s + infer_s + queue_s + act_s


def last_action_age(first_age_s: float, chunk_len: int, action_hz: float) -> float:
    return first_age_s + (chunk_len - 1) / action_hz


def coverage_margin(chunk_len: int, action_hz: float, sense_s: float, infer_s: float) -> float:
    return chunk_len / action_hz - sense_s - infer_s


def largest_chunk(error_budget_m: float, speed: float, first_age_s: float, action_hz: float) -> int:
    spare = error_budget_m / speed - first_age_s
    return max(0, math.floor(spare * action_hz + 1e-9) + 1)
