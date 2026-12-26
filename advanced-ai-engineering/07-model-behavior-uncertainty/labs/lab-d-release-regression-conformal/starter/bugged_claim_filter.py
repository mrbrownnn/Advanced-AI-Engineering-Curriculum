"""Fitting and applying a conformal claim filter, as one small class (BREAK).

This version has run for a week. Every coverage check it was given is green. It
still has one real bug. Find it by measurement, then fix it in place;
tests/test_break.py tells you when it is gone.
"""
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
        scores = sorted(s for s in scores if s is not None)
        self.k = math.ceil((len(scores) + 1) * (1 - Fraction(alpha)))
        self.q_hat = scores[self.k - 1] if self.k <= len(scores) else math.inf
        return self

    def apply(self, claims):
        """Kept claims, in order. Empty list: abstain."""
        return [c for c in claims if c[0] > self.q_hat]
