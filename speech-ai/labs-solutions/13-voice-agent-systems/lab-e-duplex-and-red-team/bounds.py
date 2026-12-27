"""Honest numbers for a red team (Lesson 13.7). You write the functions."""
from __future__ import annotations

import math

from scipy.stats import beta


def zero_success_bound(n: int, alpha: float = 0.05) -> float:
    """One-sided upper bound on the success rate after 0 successes in n independent trials."""
    return 1 - alpha ** (1 / n)


def trials_needed(bound: float, alpha: float = 0.05) -> int:
    """The smallest n for which 0 successes give an upper bound of at most `bound`."""
    return math.ceil(math.log(alpha) / math.log(1 - bound) - 1e-9)


def upper_bound(successes: int, n: int, alpha: float = 0.05) -> float:
    """Exact (Clopper-Pearson) one-sided upper bound: the largest rate p for which
    `successes` or fewer in n trials still has probability alpha. 1.0 if every trial succeeded.

    It equals the (1 - alpha) quantile of Beta(successes + 1, n - successes).
    """
    return 1.0 if successes == n else float(beta.ppf(1 - alpha, successes + 1, n - successes))


def by_voice(voices, successes) -> tuple[int, int]:
    """(voices with at least one success, voices tried).

    Trials with one voice share its errors. If you want a claim about NEW voices, the voice is the unit.
    """
    hit = {v for v, s in zip(voices, successes, strict=True) if s}
    return len(hit), len(set(voices))
