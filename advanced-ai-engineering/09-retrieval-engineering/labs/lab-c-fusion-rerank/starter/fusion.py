"""Identity normalization, weighted RRF, union oracle (Lesson 9.4). Fill the TODOs."""
from __future__ import annotations


def normalize_identity(ranking, parent: dict) -> list:
    """Map each id to its article (parent.get(id, id)) and keep one entry per article.

    ranking is best first. The article takes the place of its best-ranked passage, and later
    ranks close up: ["a#0", "b#0", "a#1", "c#0"] -> ["a", "b", "c"], so c has rank 3.
    """
    raise NotImplementedError("HINT: do this per branch, before any rank is turned into a score")


def rrf(rankings, weights=None, c: float = 60) -> list[tuple[str, float]]:
    """Weighted reciprocal rank fusion: all ids with their score, best first.

    rankings: one list of ids per branch, best first; ranks start at 1. weights: one per
    branch, default 1.0 each. An id missing from a branch gets 0 from that branch. Ties by
    ascending id. ValueError if a ranking repeats an id, or if the number of weights is wrong.
    """
    raise NotImplementedError("HINT: ranks only; raw branch scores never enter the formula")


def union_recall(rankings, relevant, depth: int):
    """Share of the relevant ids found by at least one branch within `depth`.

    This is the ceiling for any fusion and any reranker over these candidates.
    None when nothing is relevant.
    """
    raise NotImplementedError("HINT: Lesson 9.4, branch opportunity loss")
