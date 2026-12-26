"""Confirmation data with a budget (Lesson 17.4)."""
from __future__ import annotations

import math

from scipy.stats import t

from optimizer import score


class HoldoutExhausted(RuntimeError):
    """The confirmation sample has no looks left."""


class Holdout:
    def __init__(self, confirm_ids, used_ids, max_looks: int = 1):
        """confirm_ids: items reserved for decisions. used_ids: every item that fed
        training or selection. Any overlap, a repeated confirmation item, or an
        empty sample raises ValueError.
        """
        self.ids = list(confirm_ids)
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("confirmation items must be non-empty and distinct")
        if set(self.ids) & set(used_ids):
            raise ValueError("confirmation items already influenced candidates")
        self.max_looks = max_looks
        self.history: list[dict] = []

    def confirm(self, world, candidate, carried, population: str = "same",
                metric: str = "valid") -> dict:
        """Paired comparison of candidate and carried-over prompt on the SAME items.

        Each call that reads outcomes spends one look; after max_looks it raises
        HoldoutExhausted without evaluating anything.

        Returns {"score","carried_score","diff","lower","upper" (95% t interval of
        the paired per-item difference), "regressions","improvements",
        "population","metric","candidate_id","look"} and appends it to history.
        A failed execution scores 0.
        """
        if len(self.history) >= self.max_looks:
            raise HoldoutExhausted("no confirmation looks left; collect a fresh sample")
        new = world.evaluate(candidate, self.ids, metric=metric, population=population)
        old = world.evaluate(carried, self.ids, metric=metric, population=population)
        new_v = [o or 0 for o in new]
        old_v = [o or 0 for o in old]
        d = [n - o for n, o in zip(new_v, old_v)]
        n = len(d)
        mean = sum(d) / n
        var = sum((x - mean) ** 2 for x in d) / (n - 1)
        half = t.ppf(0.975, n - 1) * math.sqrt(var / n)
        record = {"score": score(new), "carried_score": score(old), "diff": mean,
                  "lower": mean - half, "upper": mean + half,
                  "regressions": d.count(-1), "improvements": d.count(1),
                  "population": population, "metric": metric,
                  "candidate_id": candidate.id, "look": len(self.history) + 1}
        self.history.append(record)
        return record
