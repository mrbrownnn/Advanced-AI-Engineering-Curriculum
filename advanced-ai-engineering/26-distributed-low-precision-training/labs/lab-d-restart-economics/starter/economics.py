"""Checkpoint interval economics (Lesson 26.6). You write the TODOs. All times in seconds."""
from __future__ import annotations

import math


def waste(tau: float, stall: float, mtbf: float, restart: float) -> float:
    """First-order wasted time per unit of USEFUL time: W = C / tau + tau / (2M) + R / M."""
    raise NotImplementedError("HINT: three costs: the stall, the lost work, and the restart.")


def best_interval(stall: float, mtbf: float) -> float:
    """The interval that minimizes waste()."""
    raise NotImplementedError("HINT: set the derivative with respect to tau to zero. Which term disappears?")


def fit_mtbf(failure_times: list[float], observed: float) -> float:
    """Mean time between failures from a log that covers the time from 0 to `observed`.

    The time after the last failure is evidence too. With no failure at all, return `observed`,
    which is then only a lower bound.
    """
    raise NotImplementedError("HINT: failures per observed second is a rate. What is the total observed time?")


def gap_variation(failure_times: list[float]) -> float:
    """Standard deviation over mean of the gaps between failures (at least 3 failures).

    Near 1 for an exponential process, and clearly above 1 for bursts. Use the population
    standard deviation, and leave out the time before the first failure.
    """
    raise NotImplementedError("HINT: take differences first.")


def choose_interval(stall: float, mtbf: float, upload: float, margin: float = 1.1) -> float:
    """The interval to run: the best one, unless uploads could not keep up with it.

    Uploads run one at a time and take `upload` seconds. Leave them `margin` times that long.
    """
    raise NotImplementedError("HINT: what happens to the queue when a snapshot is made more often than one can be written?")
