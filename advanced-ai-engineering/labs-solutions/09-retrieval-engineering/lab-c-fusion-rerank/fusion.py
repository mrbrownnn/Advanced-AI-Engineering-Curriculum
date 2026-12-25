"""Reference: identity normalization, weighted RRF, and the union oracle."""
from __future__ import annotations


def normalize_identity(ranking, parent: dict) -> list:
    return list(dict.fromkeys(parent.get(i, i) for i in ranking))


def rrf(rankings, weights=None, c: float = 60) -> list[tuple[str, float]]:
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    score: dict = {}
    for ranking, w in zip(rankings, weights):
        if len(set(ranking)) != len(ranking):
            raise ValueError("a ranking lists the same id twice; normalize identity first")
        for rank, d in enumerate(ranking, 1):
            score[d] = score.get(d, 0.0) + w / (c + rank)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


def union_recall(rankings, relevant, depth: int):
    relevant = set(relevant)
    if not relevant:
        return None
    return len(relevant & {d for r in rankings for d in r[:depth]}) / len(relevant)
