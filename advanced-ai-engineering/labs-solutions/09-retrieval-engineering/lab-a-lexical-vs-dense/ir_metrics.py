"""Reference: per-query metrics with the Lesson 9.6 conventions."""
from __future__ import annotations

import math


def recall_at_k(ranking, grades: dict, k: int):
    rel = {d for d, g in grades.items() if g > 0}
    return len(rel & set(ranking[:k])) / len(rel) if rel else None


def reciprocal_rank(ranking, grades: dict, k: int):
    if not any(g > 0 for g in grades.values()):
        return None
    for i, d in enumerate(ranking[:k], 1):
        if grades.get(d, 0) > 0:
            return 1 / i
    return 0.0


def dcg(gains) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1))


def ndcg_at_k(ranking, grades: dict, k: int):
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([grades.get(d, 0) for d in ranking[:k]]) / ideal


def unjudged_at_k(ranking, grades: dict, k: int) -> int:
    return sum(d not in grades for d in ranking[:k])
