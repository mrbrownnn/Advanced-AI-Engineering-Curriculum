"""Evaluation boundary checks (Lesson 9.7). Fill the TODOs."""
from __future__ import annotations


def split_violations(train: list[dict], test: list[dict], used_for_tuning) -> list[str]:
    """Leakage found between partitions, in this order, each at most once:

    "shared query id", "duplicate query text", "test judgments used for tuning".
    Queries are {"id", "text"}. Two texts are duplicates if they contain the same words
    after lowercasing, in any order. used_for_tuning: ids of queries whose judgments were
    read by mining, filtering or model selection.
    """
    raise NotImplementedError("HINT: compare normalized text, not strings")


def hole_at_k(ranking, judged, k: int):
    """Unjudged results in the top k / results returned in the top k. None if nothing returned."""
    raise NotImplementedError("HINT: the denominator is what came back, not k")


def expand_judgments(pool: dict, runs: list[dict], adjudicate, k: int) -> dict:
    """Judge the holes of every compared system and return the larger pool.

    pool: query id -> {doc id: grade}. runs: one {query id -> ranking} per system.
    adjudicate(query id, doc id) -> grade is the expensive label: call it once per new pair
    and never for judged ones. Keep existing grades. Do not change `pool`.
    """
    raise NotImplementedError("HINT: judging only the new system's holes would favour it")
