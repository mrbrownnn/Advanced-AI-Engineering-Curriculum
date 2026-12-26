"""Checkpoint interval economics (Lesson 26.6). You write the TODOs. All times in seconds."""
from __future__ import annotations

import math


def waste(tau: float, stall: float, mtbf: float, restart: float) -> float:
    """First-order wasted time per unit of USEFUL time: W = C / tau + tau / (2M) + R / M."""
    return stall / tau + tau / (2 * mtbf) + restart / mtbf


def best_interval(stall: float, mtbf: float) -> float:
    """The interval that minimizes waste()."""
    return math.sqrt(2 * stall * mtbf)


def fit_mtbf(failure_times: list[float], observed: float) -> float:
    """Mean time between failures from a log that covers the time from 0 to `observed`.

    The time after the last failure is evidence too. With no failure at all, return `observed`,
    which is then only a lower bound.
    """
    return observed / max(1, len(failure_times))


def gap_variation(failure_times: list[float]) -> float:
    """Standard deviation over mean of the gaps between failures (at least 3 failures).

    Near 1 for an exponential process, and clearly above 1 for bursts. Use the population
    standard deviation, and leave out the time before the first failure.
    """
    gaps = [b - a for a, b in zip(failure_times, failure_times[1:])]
    mean = sum(gaps) / len(gaps)
    return math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps)) / mean


def choose_interval(stall: float, mtbf: float, upload: float, margin: float = 1.1) -> float:
    """The interval to run: the best one, unless uploads could not keep up with it.

    Uploads run one at a time and take `upload` seconds. Leave them `margin` times that long.
    """
    return max(best_interval(stall, mtbf), margin * upload)
