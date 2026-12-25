"""Candidate-table audit: opportunity, selection, and dependence (Lesson 6.2).

Table: list of rows, one per item: {"item", "gold": str, "answers": [normalized or None]}.
Every row holds the same number n of candidates, in the order they were drawn.
"""
from __future__ import annotations


def evaluate(table: list[dict], k: int, tie: str = "wrong") -> dict:
    """Accounting at width k. An invalid parse (None) is a wrong candidate.

    single      correct candidates / all n candidates, over all items
    pass_at_k   Model 3 per item over its n candidates, then averaged over items
    pooled_iid  Model 1 with p = single (the baseline to compare with, not an estimate)
    oracle      share of items whose FIRST k candidates contain a correct one
    selected    share of items whose plurality answer over the FIRST k is correct
    majority    the same with strict majority
    gap         oracle - selected: both numbers must use the same candidate sets
    invalid     invalid candidates / all n candidates
    ValueError if k is not in 1..n.
    """
    raise NotImplementedError("HINT: Two different sets are in play: all n candidates, and the first k that the selector saw.")


def answer_entropy(answers: list[str | None]) -> float:
    """Entropy in bits of the valid answers' empirical distribution. 0.0 if none is valid."""
    raise NotImplementedError("HINT: Turn valid counts into shares first.")


def duplicate_rate(answers: list[str | None]) -> float:
    """1 - distinct valid answers / valid answers. 0.0 if none is valid."""
    raise NotImplementedError("HINT: How many distinct answers did the valid candidates buy?")


def correctness_correlation(table: list[dict]) -> float:
    """Estimated correlation of correctness between two different candidates of one item.

    Use pairs of DIFFERENT candidates: a candidate is always equal to itself, so counting
    self-pairs reports correlation where there is none. With c correct among n, the share
    of ordered pairs with both correct is c(c-1) / (n(n-1)). Average it over items, then
    apply (E[X1 X2] - p^2) / (p (1 - p)) with p the overall single-sample accuracy.
    Return 0.0 when p is 0 or 1. Needs n >= 2.
    """
    raise NotImplementedError("HINT: Count pairs of different candidates that are both correct.")


def wrong_agreement(table: list[dict]) -> float | None:
    """P(two different candidates of one item give the SAME answer | both are valid and wrong).

    Pool the unordered pairs over all items. None when there is no such pair. High values
    mean the errors repeat; low values mean wrong votes split.
    """
    raise NotImplementedError("HINT: Count unordered pairs among the wrong answers, and those pairs that repeat.")
