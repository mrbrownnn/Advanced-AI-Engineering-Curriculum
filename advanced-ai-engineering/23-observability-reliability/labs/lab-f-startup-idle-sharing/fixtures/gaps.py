"""Synthetic idle-gap traces (seconds) with the same mean but different shapes."""
from __future__ import annotations

import numpy as np


def gap_trace(shape: str, n: int = 20_000, mean: float = 600.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if shape == "exponential":
        return rng.exponential(mean, n)
    if shape == "long_tail":       # lognormal, sigma = 2: many short gaps, a few very long
        sigma = 2.0
        return rng.lognormal(np.log(mean) - sigma ** 2 / 2, sigma, n)
    if shape == "periodic_jitter": # a scheduled client: gaps close to the mean
        return rng.uniform(0.8 * mean, 1.2 * mean, n)
    raise ValueError(shape)
