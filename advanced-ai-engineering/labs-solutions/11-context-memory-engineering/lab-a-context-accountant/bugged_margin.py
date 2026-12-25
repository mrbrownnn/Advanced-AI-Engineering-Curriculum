"""Instructor version of starter/bugged_margin.py: the bug is fixed.

Correction: the rate is a fraction of the heuristic count, which is what reserve() multiplies.
"""
from __future__ import annotations

import math


class MarginModel:
    def __init__(self):
        self.rates: dict[str, float] = {}
        self.seen: dict[str, int] = {}

    def fit(self, samples: list[dict]) -> "MarginModel":
        for s in samples:
            shortfall = max(0, s["exact"] - s["heuristic"])
            rate = shortfall / s["heuristic"]
            self.rates[s["stratum"]] = max(self.rates.get(s["stratum"], 0.0), rate)
            self.seen[s["stratum"]] = self.seen.get(s["stratum"], 0) + 1
        return self

    def reserve(self, stratum: str, heuristic: int) -> int:
        """Tokens to budget for content whose heuristic count is `heuristic`."""
        return heuristic + math.ceil(round(self.rates[stratum] * heuristic, 9))
