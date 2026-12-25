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
        raise NotImplementedError("HINT: what would make this data no longer independent?")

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
        raise NotImplementedError("HINT: same items for both prompts; spend the budget before you read")
