"""Reference: timing with an injectable clock."""
from __future__ import annotations

import math


def time_calls(call, clock, warmup: int, repeats: int) -> tuple[list[float], list[float]]:
    times = []
    for _ in range(warmup + repeats):
        start = clock()
        call()
        times.append(clock() - start)
    return times[:warmup], times[warmup:]


def rtf(compute_s: float, samples: int, sample_rate: int) -> float:
    return compute_s * sample_rate / samples


def nearest_rank(values, q: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(round(q * len(ordered), 9)) - 1]


def ready_times(plan, compute_s, hop: int, sample_rate: int) -> list[float]:
    out, free = [], 0.0
    for step, cost in zip(plan, compute_s):
        free = max(free, step.high * hop / sample_rate) + cost
        out.append(free)
    return out


def playback_gaps(plan, ready_s, hop: int, sample_rate: int) -> list[float]:
    gaps, end = [], ready_s[0] + (plan[0].stop - plan[0].start) * hop / sample_rate
    for step, ready in zip(plan[1:], ready_s[1:]):
        begin = max(end, ready)
        gaps.append(begin - end)
        end = begin + (step.stop - step.start) * hop / sample_rate
    return gaps
