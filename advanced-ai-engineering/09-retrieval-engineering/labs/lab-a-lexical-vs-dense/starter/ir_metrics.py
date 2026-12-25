"""Per-query relevance metrics (Lesson 9.6 conventions). Fill the TODOs.

grades: every judged document of the query -> grade (0 = judged, not relevant).
ranking: document ids, best first, without duplicates. Relevant means grade > 0.
A query without any relevant document has no defined value: return None, not 0.
Labs C, D and E import this module.
"""
from __future__ import annotations


def recall_at_k(ranking, grades: dict, k: int):
    """Relevant documents in the top k / all relevant documents."""
    raise NotImplementedError("HINT: the denominator does not depend on the ranking")


def reciprocal_rank(ranking, grades: dict, k: int):
    """1 / rank of the first relevant document in the top k; 0.0 if there is none."""
    raise NotImplementedError("HINT: ranks start at 1")


def ndcg_at_k(ranking, grades: dict, k: int):
    """DCG@k / IDCG@k with linear gain (the grade) and discount log2(rank + 1).

    An unjudged document has gain 0.
    """
    raise NotImplementedError("HINT: which documents build the ideal list?")


def unjudged_at_k(ranking, grades: dict, k: int) -> int:
    """How many of the top k have no judgment at all. A judged grade 0 is not unjudged."""
    raise NotImplementedError("HINT: absent from grades is not the same as graded 0")
