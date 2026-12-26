"""Bounds and intervals of Lesson 16.5. You write these. All assume IID trials."""
from __future__ import annotations


def zero_failure_upper(n: int, alpha: float = 0.05) -> float:
    """One-sided upper bound on p after 0 failures in n trials. ValueError if n < 1."""
    raise NotImplementedError("HINT: how likely is a clean run if the rate is p?")


def required_trials(p_star: float, alpha: float = 0.05) -> int:
    """Smallest clean n that supports the claim p <= p_star."""
    raise NotImplementedError("HINT: solve the same equation for n, then round the right way")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval. Handle k == 0 and k == n. ValueError unless 0 <= k <= n, n >= 1."""
    raise NotImplementedError("HINT: scipy.stats.beta.ppf, two different parameter pairs")
