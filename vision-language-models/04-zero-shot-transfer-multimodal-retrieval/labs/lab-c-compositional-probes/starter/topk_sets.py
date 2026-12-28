"""Which top-k sets can one vector per document realize? (Lesson 4.5). You write the TODOs.

`docs` is (N, D), `queries` is (Q, D), `sets` is an integer array (Q, k): the documents that must be on top.
Scores are plain inner products. There is no encoder here: all vectors are free.
"""
from __future__ import annotations

import numpy as np


def all_sets(n: int, k: int) -> np.ndarray:
    """Every k-subset of range(n), one sorted row each, in lexicographic order."""
    raise NotImplementedError("HINT: itertools has it. 40 choose 2 is 780 rows.")


def margins(queries, docs, sets) -> np.ndarray:
    """(Q,) smallest score inside the set minus largest score outside it."""
    raise NotImplementedError("HINT: the order inside the set does not matter. One outsider above any member breaks it.")


def realized_share(queries, docs, sets) -> float:
    """Share of sets with a strictly positive margin."""
    raise NotImplementedError("HINT: a tie between a member and an outsider does not realize the set.")


def curve_solution(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(queries, docs) in D = 4 that realize every pair of n documents, without any training.

    Document i is (x, x^2, x^3, x^4) with x = x_i, n equally spaced values from -1 to 1. Queries follow all_sets(n, 2).
    For the pair (a, b), the polynomial -(x - x_a)^2 (x - x_b)^2 is 0 at both and negative elsewhere.
    """
    raise NotImplementedError("HINT: multiply out (x^2 - s x + p)^2 with s = x_a + x_b, p = x_a x_b. The constant "
                              "term is equal for all documents, so you can drop it.")


def set_loss(queries, docs, sets):
    """Torch scalar for training free vectors: mean over queries of log(1 + sum over (member, outsider) of
    exp(score of outsider - score of member)). Use the stable logsumexp form."""
    raise NotImplementedError("HINT: the double sum factorizes: logsumexp(outsiders) + logsumexp(-members). Then softplus.")
