"""Listening-test statistics (Lesson 12.4). You write the bodies.

A rating matrix is [listeners, items]. ACR ratings are 1..5, MUSHRA scores 0..100.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def t_interval(ratings, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) with a Student-t quantile, treating every rating as independent.

    Any shape; at least two ratings, else ValueError.
    """
    x = np.asarray(ratings, float).ravel()
    if len(x) < 2:
        raise ValueError("one rating has no spread")
    half = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def panel_bootstrap(ratings, replicates: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): a 95% percentile interval that resamples listeners AND items.

    Each replicate draws listeners with replacement and, independently, items with replacement,
    and averages the resulting matrix. Use np.percentile(values, [2.5, 97.5]).
    """
    x = np.asarray(ratings, float)
    n_l, n_i = x.shape
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(n_l, size=n_l)][:, rng.integers(n_i, size=n_i)].mean() for _ in range(replicates)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def screen_mushra(hidden_ref, mid_anchor) -> list[int]:
    """Assessors to exclude under BS.1534-3 post-screening, as in Lesson 12.4. Both [assessors, items].

    Exclude an assessor who rates the hidden reference below 90 on more than 15% of the items, or
    the mid anchor above 90 on more than 15% of the items. An item on which more than 25% of the
    assessors rate the mid anchor above 90 cannot count against anyone under the second rule.
    Both percentages are taken over ALL items. Return sorted indices.
    """
    ref, mid = np.asarray(hidden_ref), np.asarray(mid_anchor)
    high = mid > 90
    usable = high.mean(0) <= 0.25
    bad = ((ref < 90).mean(1) > 0.15) | ((high & usable).mean(1) > 0.15)
    return np.flatnonzero(bad).tolist()


def all_separated(intervals) -> bool:
    """True when no two (mean, low, high) intervals overlap. Touching ends count as overlap."""
    s = sorted(intervals, key=lambda t: t[1])
    return all(a[2] < b[1] for a, b in zip(s, s[1:]))
