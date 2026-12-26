"""Clusters and leak-resistant splits (Lesson 8.4).

Event rows are dicts with "entity", "t" (time), "x", "y". Splits are lists of row
indices in ascending order.
"""
from __future__ import annotations


def cluster(ids, pairs) -> dict[str, str]:
    """Map each id to the canonical id of its cluster: the smallest id in it.

    pairs lists matched ids. Clusters are the connected components of that graph, so
    a~b and b~c put a and c together even if a and c never matched.
    """
    raise NotImplementedError("HINT: a union-find or a graph walk; one pass over the pairs is not enough by itself")


def split_rows(rows, cutoff: float | None = None, held_out=None) -> tuple[list[int], list[int], list[int]]:
    """Return (train, test, dropped).

    - cutoff only: rows with t < cutoff train, the others test.
    - held_out only: rows of held_out entities test, the others train.
    - both: train rows satisfy both train rules, test rows satisfy both test rules,
      and rows that satisfy one of each are dropped.
    - neither: ValueError.
    """
    raise NotImplementedError("HINT: with two rules, some rows belong to neither side; do not force them into one")


def audit_split(rows, train, test, cluster_of=None) -> dict:
    """Count what crosses the boundary. Do not assume how the split was made.

    - shared_rows: indices on both sides
    - shared_entities: entities on both sides
    - test_rows_before_train_end: test rows with t <= the newest training t
    - shared_clusters: only when cluster_of (row index -> cluster id) is given
    """
    raise NotImplementedError("HINT: each count is one entry point from Lesson 8.4")
