"""First-order cost of collectives and of a tensor-parallel step. You write this file.

Units: seconds, bytes, bytes per second. S is the full tensor that each rank holds.
"""
from __future__ import annotations

import numpy as np


def bus_factor(op: str, n: int) -> float:
    """nccl-tests factor: bus bandwidth = factor * S / time.

    op is one of all_reduce, reduce_scatter, all_gather, all_to_all, broadcast, reduce.
    Raise ValueError for anything else.
    """
    raise NotImplementedError("HINT: an all-reduce is a reduce-scatter followed by an all-gather.")


def all_reduce_time(size: float, n: int, alpha: float, b_bus: float) -> float:
    """T_AR in seconds. With one rank there is no communication, so the time is 0."""
    raise NotImplementedError("HINT: one term does not depend on the size.")


def message_bytes(tokens: int, d_model: int, bytes_per_value: int) -> int:
    """Size of one TP all-reduce. tokens = sequences in a decode step, or prefill chunk length."""
    raise NotImplementedError(
        "HINT: the result of the row-parallel layer has one vector of d_model values per "
        "token.")


def step_time(single_rank_s: float, n: int, layers: int, t_ar: float) -> float:
    """Step time at TP degree n: compute divides evenly, communication does not."""
    raise NotImplementedError("HINT: two all-reduces per layer (Lesson 20.3).")


def largest_all_reduce_time_to_match(target_step_s: float, single_rank_s: float, n: int, layers: int) -> float:
    """Slowest T_AR for which a TP-n step still finishes in target_step_s. 0 if none does."""
    raise NotImplementedError("HINT: solve step_time for t_ar.")


def fit_all_reduce(sizes, times, n: int) -> tuple[float, float]:
    """Fit (alpha, b_bus) to measured times.

    Minimise the sum of squared RELATIVE errors, ((model - time) / time)**2. The sizes span a
    factor of 4096. With absolute errors the largest message decides everything and alpha is noise.
    """
    raise NotImplementedError(
        "HINT: divide each row of the linear system, and its right side, by the measured "
        "time.")
