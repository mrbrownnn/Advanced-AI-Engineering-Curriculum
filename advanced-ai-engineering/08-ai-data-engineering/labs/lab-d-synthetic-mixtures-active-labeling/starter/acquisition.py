"""Query strategies, label cost and adjudication (Lesson 8.6).

p is the model's P(y = 1) per pool item. An "order" is an array of pool indices,
best candidate first.
"""
from __future__ import annotations

import numpy as np


def uncertainty(p) -> np.ndarray:
    """1 at p = 0.5, 0 at p = 0 or 1, linear in between."""
    raise NotImplementedError("HINT: distance from the decision boundary in probability")


def uncertain_order(p) -> np.ndarray:
    """All pool indices, most uncertain first. Ties: lower index first."""
    raise NotImplementedError("HINT: a stable sort keeps ties in order")


def diverse_order(p, x, k: int, factor: int = 5) -> np.ndarray:
    """At most k indices: uncertain AND spread out (farthest-first).

    Candidates are the k * factor most uncertain items. Take the most uncertain one
    first. Then repeatedly take the candidate whose distance to its nearest already
    chosen item is largest (Euclidean in x). No index twice. Ties: the more
    uncertain candidate. A pool smaller than k returns every item once.
    """
    raise NotImplementedError("HINT: keep one distance per candidate and update it after each pick")


def fill_budget(order, minutes, budget: float) -> tuple[list[int], float]:
    """Take items in the given order until the next one would exceed `budget` minutes.

    Stop there; do not skip ahead to cheaper items. Return (indices, minutes used).
    """
    raise NotImplementedError("HINT: skipping expensive items would quietly change the query strategy")


def adjudicate(votes) -> tuple[int | None, str]:
    """Combine votes (0, 1 or None = abstain) into (label, status).

    "agreed": at least two votes cast and all equal. "majority": at least two cast
    and one side is larger. Otherwise (None, "escalate"): a tie or fewer than two.
    """
    raise NotImplementedError("HINT: an abstention is information, not a zero")


def rater_disagreement(all_votes) -> list[float | None]:
    """Per rater: share of items where the rater differs from the others.

    "The others" is adjudicate() on the remaining votes. Skip items where the rater
    abstained or the others give no label. None if nothing is left.
    """
    raise NotImplementedError("HINT: a rater must not vote in the jury that judges that rater")


def round_economics(items: int, minutes_per_item: float, rate: float, gain: float) -> dict:
    """{"hours", "cost", "gain_per_100", "cost_per_point"} for one acquisition round.

    rate is money per hour, gain is holdout points. cost_per_point is None when
    gain <= 0.
    """
    raise NotImplementedError("HINT: the four formulas are under the Lesson 8.6 table")


def utility_at_cost(curve, cost: float) -> float:
    """Holdout utility already reached at `cost`. curve is [(cumulative cost, utility)].

    Use the last affordable point; do not interpolate towards a point that has not
    been paid for. Points may come unsorted. ValueError if none is affordable.
    """
    raise NotImplementedError("HINT: compare strategies at equal spend, not at equal round number")
