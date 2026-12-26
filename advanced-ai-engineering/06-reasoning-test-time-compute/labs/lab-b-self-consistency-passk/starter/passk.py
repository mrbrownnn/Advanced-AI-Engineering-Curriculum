"""The four probability models of Lesson 6.2. Pure functions, no sampling."""
from __future__ import annotations


def iid_pass_at_k(p: float, k: int) -> float:
    """Model 1. P(at least one of k independent candidates is correct), one common p.

    ValueError unless 0 <= p <= 1 and k >= 1.
    """
    raise NotImplementedError("HINT: What must happen for no candidate to be correct?")


def population_pass_at_k(p_items: list[float], k: int) -> float:
    """Model 2. Population pass@k for a random item, given each item's own p_i."""
    raise NotImplementedError("HINT: Per item first, then the average.")


def finite_pass_at_k(n: int, c: int, k: int) -> float:
    """Model 3. P(a uniformly chosen size-k subset of n observed candidates holds a correct one).

    n candidates observed for ONE item, c of them correct. Duplicated answers are still
    separate candidates. ValueError unless 1 <= k <= n and 0 <= c <= n.
    """
    raise NotImplementedError("HINT: Count the size-k subsets without a correct candidate.")


def majority_correct(p: float, k: int) -> float:
    """Model 4. P(more than k/2 of k independent votes are correct). k must be odd (ValueError)."""
    raise NotImplementedError("HINT: Add the probability of every winning number of correct votes.")


def same_item_correlation(p_items: list[float]) -> float:
    """Correlation of the 0/1 correctness of two candidates for the same random item.

    Draws are independent given the item; items have different p_i (Worked Example C).
    Return 0.0 when correctness has no variance (mean p is 0 or 1).
    """
    raise NotImplementedError("HINT: Given the item, the draws are independent. What is E[X1 X2] then?")
