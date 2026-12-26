"""Bounds and intervals of Lesson 16.5. You write these. All assume IID trials."""
from __future__ import annotations

import math

from scipy.stats import beta


def zero_failure_upper(n: int, alpha: float = 0.05) -> float:
    """One-sided upper bound on p after 0 failures in n trials. ValueError if n < 1."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return 1 - alpha ** (1 / n)


def required_trials(p_star: float, alpha: float = 0.05) -> int:
    """Smallest clean n that supports the claim p <= p_star."""
    return math.ceil(math.log(alpha) / math.log(1 - p_star))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval. Handle k == 0 and k == n. ValueError unless 0 <= k <= n, n >= 1."""
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need n >= 1 and 0 <= k <= n")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi
