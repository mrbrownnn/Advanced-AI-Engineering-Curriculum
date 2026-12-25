"""Filtering policies and their ground truth (Lesson 9.3). Fill the TODOs."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Found:
    ids: list               # nodes, nearest first, at most k, all allowed
    work: int               # distance evaluations, all attempts together
    fallback: bool = False  # True when an approximate attempt was thrown away for an exact scan


def exact_filtered(graph, q, k, allowed) -> Found:
    """Exact top k among the `allowed` nodes (a set). Ties by ascending node.

    work = number of allowed nodes. Empty filter: no ids, no work.
    """
    raise NotImplementedError("HINT: score only the allowed nodes with graph.distance_to(q)")


def ann_recall(approx_ids, exact_ids):
    """|A and E| / |E|, order ignored. None when the exact set is empty."""
    raise NotImplementedError("HINT: fewer than k allowed nodes means |E| < k")


def filtered_search(graph, q, k, ef, allowed, policy, oversample=4) -> Found:
    """Search under a filter.

    "post":    unfiltered search for k * oversample hits (beam at least that wide), then
               drop what is not allowed. May return fewer than k.
    "walk":    pass the filter into the graph walk.
    "guarded": Lucene-style. At most k allowed nodes: exact scan, no walk, fallback stays
               False. Otherwise walk with visit_limit = len(allowed) + 1. If the walk hit
               the limit or found fewer than k, run the exact scan (fallback=True). The
               work of the failed walk still counts.
    Any other policy raises ValueError.
    """
    raise NotImplementedError("HINT: Lesson 9.3 diagram 'Filter admits documents in one segment'")
