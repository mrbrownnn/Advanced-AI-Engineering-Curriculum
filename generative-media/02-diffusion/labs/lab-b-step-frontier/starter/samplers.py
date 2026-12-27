"""Timestep spacing and the DDIM family (Lesson GM2.3). You write this file.

Timesteps are 0-based indices into abar, as in LAB A: index 0 is the least noisy trained
step, T - 1 the noisiest. The clean end of the chain has alpha-bar = 1 and is not in abar.
"""
from __future__ import annotations

import numpy as np

from targets import to_x0_eps


def timesteps(T: int, n: int, spacing: str) -> list[int]:
    """n indices in decreasing order, as Python ints. The rules of section 05's source trace:

    leading    multiples of T // n, starting from 0
    trailing   round(T - i * T / n) - 1 for i = 0..n-1
    linspace   rounded, evenly spaced from T - 1 to 0 (n = 1 gives just T - 1)
    ValueError for another spacing, or unless 1 <= n <= T.
    """
    raise NotImplementedError("HINT: print the list for T = 1000, n = 50 and read its first value.")


def ddim_sigma(abar_t: float, abar_next: float, eta: float) -> float:
    """Standard deviation of the fresh noise for a move from abar_t to abar_next > abar_t."""
    raise NotImplementedError("HINT: it uses the two alpha-bar values of THIS move, not a per-step beta.")


def ddim_step(x0_hat, eps_hat, abar_t: float, abar_next: float, eta: float, z):
    """One update. z is standard normal noise like x0_hat (or 0.0 when eta is 0).

    Rounding can make the value under the middle square root slightly negative when
    eta = 1; treat it as 0. abar_next = 1 must return x0_hat exactly.
    """
    raise NotImplementedError("HINT: re-noise the clean estimate to the next level, partly with old noise, partly with new.")


def sample(predict, kind: str, abar, steps, eta: float, x_start, rng):
    """Run the whole chain. Return (samples, NFE).

    predict(x, t) is one network call; kind is its prediction type (LAB A). steps is a list
    from timesteps(). Start from a copy of x_start; do not modify it. After the last index,
    move to the clean end. Draw from rng only when eta > 0. NFE is the number of calls made.
    """
    raise NotImplementedError("HINT: for each index you need its own alpha-bar and the one it moves to.")
