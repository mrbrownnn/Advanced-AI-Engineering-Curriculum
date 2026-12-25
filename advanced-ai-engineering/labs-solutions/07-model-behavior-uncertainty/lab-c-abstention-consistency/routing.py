"""Threshold sweep and operating-point choice (Lesson 7.3).

Rule: deliver the answer when score >= t, otherwise send the item to a fallback.
"""
from __future__ import annotations

import numpy as np


def operating_point(scores, correct, t: float, *, gain: float, harm: float, fallback_cost: float,
                    fallback_success: float = 1.0, fallback_fail_cost: float = 0.0) -> dict:
    """Metrics for one threshold. scores and correct (0/1) are parallel arrays.

    Utility per item: +gain for an accepted right answer, -harm for an accepted
    wrong one. A rejected item always costs fallback_cost, and the fallback fails
    with probability 1 - fallback_success, which costs fallback_fail_cost more (use
    the expected value; draw nothing at random). A resolved fallback adds no gain.
    All three costs are given as positive numbers.

    Return {"t", "coverage", "accepted_wrong", "risk", "rejected",
    "rejected_right", "utility"}. Counts are ints. "risk" is wrong / accepted,
    and None when nothing is accepted. "utility" is the mean over ALL items.
    """
    s, y = np.asarray(scores, float), np.asarray(correct, int)
    acc = s >= t
    n, n_acc = len(s), int(acc.sum())
    right = int(y[acc].sum())
    wrong, rejected = n_acc - right, n - n_acc
    per_reject = fallback_cost + (1 - fallback_success) * fallback_fail_cost
    return {"t": float(t), "coverage": n_acc / n, "accepted_wrong": wrong,
            "risk": wrong / n_acc if n_acc else None, "rejected": rejected,
            "rejected_right": int(y.sum()) - right,
            "utility": (gain * right - harm * wrong - per_reject * rejected) / n}


def sweep(scores, correct, **costs) -> list[dict]:
    """operating_point at every threshold that changes the accepted set.

    Thresholds: each distinct score, ascending (the lowest one accepts everything),
    then math.inf (accepts nothing).
    """
    ts = [*np.unique(np.asarray(scores, float)), np.inf]
    return [operating_point(scores, correct, t, **costs) for t in ts]


def select_threshold(rows: list[dict], n: int, capacity: float) -> dict | None:
    """Best feasible row: highest utility with rejected / n <= capacity.

    n is the number of items behind the rows. On equal utility prefer higher
    coverage. None when no row is feasible. Call this on the selection split only.
    """
    ok = [r for r in rows if r["rejected"] <= capacity * n + 1e-9]
    return max(ok, key=lambda r: (r["utility"], r["coverage"])) if ok else None
