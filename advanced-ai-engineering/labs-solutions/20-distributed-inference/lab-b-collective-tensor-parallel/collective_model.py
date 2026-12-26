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
    if op == "all_reduce":
        return 2 * (n - 1) / n
    if op in ("reduce_scatter", "all_gather", "all_to_all"):
        return (n - 1) / n
    if op in ("broadcast", "reduce"):
        return 1.0
    raise ValueError(op)


def all_reduce_time(size: float, n: int, alpha: float, b_bus: float) -> float:
    """T_AR in seconds. With one rank there is no communication, so the time is 0."""
    if n == 1:
        return 0.0
    return alpha + bus_factor("all_reduce", n) * size / b_bus


def message_bytes(tokens: int, d_model: int, bytes_per_value: int) -> int:
    """Size of one TP all-reduce. tokens = sequences in a decode step, or prefill chunk length."""
    return tokens * d_model * bytes_per_value


def step_time(single_rank_s: float, n: int, layers: int, t_ar: float) -> float:
    """Step time at TP degree n: compute divides evenly, communication does not."""
    return single_rank_s / n + 2 * layers * t_ar


def largest_all_reduce_time_to_match(target_step_s: float, single_rank_s: float, n: int, layers: int) -> float:
    """Slowest T_AR for which a TP-n step still finishes in target_step_s. 0 if none does."""
    return max(0.0, (target_step_s - single_rank_s / n) / (2 * layers))


def fit_all_reduce(sizes, times, n: int) -> tuple[float, float]:
    """Fit (alpha, b_bus) to measured times.

    Minimise the sum of squared RELATIVE errors, ((model - time) / time)**2. The sizes span a
    factor of 4096. With absolute errors the largest message decides everything and alpha is noise.
    """
    s, t = np.asarray(sizes, float), np.asarray(times, float)
    a = np.stack([np.ones_like(s), bus_factor("all_reduce", n) * s], axis=1) / t[:, None]
    alpha, inverse_b = np.linalg.lstsq(a, np.ones_like(t), rcond=None)[0]
    return float(alpha), float(1 / inverse_b)
