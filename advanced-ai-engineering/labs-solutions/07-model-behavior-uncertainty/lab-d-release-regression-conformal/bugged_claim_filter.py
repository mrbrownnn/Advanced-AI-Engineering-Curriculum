"""Corrected version of the BREAK module. See BREAK_KEY.md."""
from __future__ import annotations

import math
from fractions import Fraction


def worst_false_score(claims):
    """Score of the most-trusted false claim in one output, or None."""
    false = [s for s, ok in claims if not ok]
    return max(false) if false else None


class ClaimFilter:
    """fit() on labeled calibration outputs, then apply() to new claims."""

    def fit(self, calibration, alpha: str) -> "ClaimFilter":
        scores = [worst_false_score(claims) for claims in calibration]
        # An output with no false claim is still a calibration output: it ranks lowest.
        scores = sorted(-math.inf if s is None else s for s in scores)
        self.k = math.ceil((len(scores) + 1) * (1 - Fraction(alpha)))
        self.q_hat = scores[self.k - 1] if self.k <= len(scores) else math.inf
        return self

    def apply(self, claims):
        """Kept claims, in order. Empty list: abstain."""
        return [c for c in claims if c[0] > self.q_hat]
