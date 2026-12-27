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
    raise NotImplementedError("HINT: scipy.stats.t.ppf gives the quantile. Which standard deviation divides by n - 1?")


def panel_bootstrap(ratings, replicates: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): a 95% percentile interval that resamples listeners AND items.

    Each replicate draws listeners with replacement and, independently, items with replacement,
    and averages the resulting matrix. Use np.percentile(values, [2.5, 97.5]).
    """
    raise NotImplementedError("HINT: one draw of rows and one draw of columns per replicate.")


def screen_mushra(hidden_ref, mid_anchor) -> list[int]:
    """Assessors to exclude under BS.1534-3 post-screening, as in Lesson 12.4. Both [assessors, items].

    Exclude an assessor who rates the hidden reference below 90 on more than 15% of the items, or
    the mid anchor above 90 on more than 15% of the items. An item on which more than 25% of the
    assessors rate the mid anchor above 90 cannot count against anyone under the second rule.
    Both percentages are taken over ALL items. Return sorted indices.
    """
    raise NotImplementedError("HINT: find the items that cannot be used first. Is 15% itself allowed?")


def all_separated(intervals) -> bool:
    """True when no two (mean, low, high) intervals overlap. Touching ends count as overlap."""
    raise NotImplementedError("HINT: sort them. Which pairs do you still have to compare?")
