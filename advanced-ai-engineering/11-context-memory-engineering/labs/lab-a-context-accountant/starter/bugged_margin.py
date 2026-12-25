"""A complete margin model with one real bug (BREAK). It runs and its output looks reasonable.

Used by experiments/run_admission.py as the policy "team_margin". Compare what it reserves with
what the toy server counts. Fix it here; tests/test_break.py passes once the bug is gone.
"""
from __future__ import annotations

import math


class MarginModel:
    def __init__(self):
        self.rates: dict[str, float] = {}
        self.seen: dict[str, int] = {}

    def fit(self, samples: list[dict]) -> "MarginModel":
        """Largest observed relative under-count per stratum. Samples as in counting.error_summary."""
        for s in samples:
            shortfall = max(0, s["exact"] - s["heuristic"])
            rate = shortfall / s["exact"]
            self.rates[s["stratum"]] = max(self.rates.get(s["stratum"], 0.0), rate)
            self.seen[s["stratum"]] = self.seen.get(s["stratum"], 0) + 1
        return self

    def reserve(self, stratum: str, heuristic: int) -> int:
        """Tokens to budget for content whose heuristic count is `heuristic`."""
        return heuristic + math.ceil(round(self.rates[stratum] * heuristic, 9))
