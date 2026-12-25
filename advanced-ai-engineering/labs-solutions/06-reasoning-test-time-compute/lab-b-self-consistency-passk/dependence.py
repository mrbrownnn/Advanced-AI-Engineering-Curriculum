"""Candidate-table audit: opportunity, selection, and dependence (Lesson 6.2).

Table: list of rows, one per item: {"item", "gold": str, "answers": [normalized or None]}.
Every row holds the same number n of candidates, in the order they were drawn.
"""
from __future__ import annotations

from collections import Counter
from math import log2

from passk import finite_pass_at_k, iid_pass_at_k
from voting import plurality, strict_majority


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
    n = len(table[0]["answers"])
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    N = len(table)
    c = [sum(a == r["gold"] for a in r["answers"]) for r in table]
    single = sum(c) / (N * n)
    oracle = sum(r["gold"] in r["answers"][:k] for r in table) / N
    selected = sum(plurality(r["answers"][:k], tie) == r["gold"] for r in table) / N
    return {"k": k, "single": single, "pass_at_k": sum(finite_pass_at_k(n, x, k) for x in c) / N,
            "pooled_iid": iid_pass_at_k(single, k), "oracle": oracle, "selected": selected,
            "majority": sum(strict_majority(r["answers"][:k]) == r["gold"] for r in table) / N,
            "gap": oracle - selected, "invalid": sum(a is None for r in table for a in r["answers"]) / (N * n)}


def answer_entropy(answers: list[str | None]) -> float:
    """Entropy in bits of the valid answers' empirical distribution. 0.0 if none is valid."""
    counts = Counter(a for a in answers if a is not None)
    n = sum(counts.values())
    return sum(-c / n * log2(c / n) for c in counts.values()) + 0.0


def duplicate_rate(answers: list[str | None]) -> float:
    """1 - distinct valid answers / valid answers. 0.0 if none is valid."""
    valid = [a for a in answers if a is not None]
    return 1 - len(set(valid)) / len(valid) if valid else 0.0


def correctness_correlation(table: list[dict]) -> float:
    """Estimated correlation of correctness between two different candidates of one item.

    Use pairs of DIFFERENT candidates: a candidate is always equal to itself, so counting
    self-pairs reports correlation where there is none. With c correct among n, the share
    of ordered pairs with both correct is c(c-1) / (n(n-1)). Average it over items, then
    apply (E[X1 X2] - p^2) / (p (1 - p)) with p the overall single-sample accuracy.
    Return 0.0 when p is 0 or 1. Needs n >= 2.
    """
    n = len(table[0]["answers"])
    c = [sum(a == r["gold"] for a in r["answers"]) for r in table]
    p = sum(c) / (len(table) * n)
    if p in (0, 1):
        return 0.0
    both = sum(x * (x - 1) for x in c) / (len(table) * n * (n - 1))
    return (both - p * p) / (p * (1 - p))


def wrong_agreement(table: list[dict]) -> float | None:
    """P(two different candidates of one item give the SAME answer | both are valid and wrong).

    Pool the unordered pairs over all items. None when there is no such pair. High values
    mean the errors repeat; low values mean wrong votes split.
    """
    same = total = 0
    for r in table:
        counts = Counter(a for a in r["answers"] if a is not None and a != r["gold"])
        w = sum(counts.values())
        total += w * (w - 1) // 2
        same += sum(x * (x - 1) // 2 for x in counts.values())
    return same / total if total else None
