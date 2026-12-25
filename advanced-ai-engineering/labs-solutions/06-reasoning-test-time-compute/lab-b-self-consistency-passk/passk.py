"""The four probability models of Lesson 6.2. Pure functions, no sampling."""
from __future__ import annotations

from math import comb


def _check(p: float, k: int) -> None:
    if not 0 <= p <= 1 or k < 1:
        raise ValueError("need 0 <= p <= 1 and k >= 1")


def iid_pass_at_k(p: float, k: int) -> float:
    """Model 1. P(at least one of k independent candidates is correct), one common p.

    ValueError unless 0 <= p <= 1 and k >= 1.
    """
    _check(p, k)
    return 1 - (1 - p) ** k


def population_pass_at_k(p_items: list[float], k: int) -> float:
    """Model 2. Population pass@k for a random item, given each item's own p_i."""
    return sum(iid_pass_at_k(p, k) for p in p_items) / len(p_items)


def finite_pass_at_k(n: int, c: int, k: int) -> float:
    """Model 3. P(a uniformly chosen size-k subset of n observed candidates holds a correct one).

    n candidates observed for ONE item, c of them correct. Duplicated answers are still
    separate candidates. ValueError unless 1 <= k <= n and 0 <= c <= n.
    """
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("need 1 <= k <= n and 0 <= c <= n")
    return 1 - comb(n - c, k) / comb(n, k)


def majority_correct(p: float, k: int) -> float:
    """Model 4. P(more than k/2 of k independent votes are correct). k must be odd (ValueError)."""
    _check(p, k)
    if k % 2 == 0:
        raise ValueError("k must be odd")
    return sum(comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range((k + 1) // 2, k + 1))


def same_item_correlation(p_items: list[float]) -> float:
    """Correlation of the 0/1 correctness of two candidates for the same random item.

    Draws are independent given the item; items have different p_i (Worked Example C).
    Return 0.0 when correctness has no variance (mean p is 0 or 1).
    """
    m = sum(p_items) / len(p_items)
    if m * (1 - m) == 0:
        return 0.0
    return (sum(p * p for p in p_items) / len(p_items) - m * m) / (m * (1 - m))
