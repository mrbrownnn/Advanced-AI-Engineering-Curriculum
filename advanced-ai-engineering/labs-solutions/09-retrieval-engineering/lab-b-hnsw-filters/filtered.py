"""Reference: exact filtered ground truth and three filtering policies."""
from __future__ import annotations

from dataclasses import dataclass

from hnsw_search import search


@dataclass
class Found:
    ids: list
    work: int
    fallback: bool = False


def exact_filtered(graph, q, k, allowed) -> Found:
    nodes = sorted(allowed)
    if not nodes:
        return Found([], 0)
    d = graph.distance_to(q)(nodes)
    return Found([n for _, n in sorted(zip(d.tolist(), nodes))[:k]], len(nodes))


def ann_recall(approx_ids, exact_ids):
    if not exact_ids:
        return None
    return len(set(approx_ids) & set(exact_ids)) / len(set(exact_ids))


def filtered_search(graph, q, k, ef, allowed, policy, oversample=4) -> Found:
    if policy == "post":
        r = search(graph, q, k * oversample, max(ef, k * oversample))
        return Found([n for _, n in r.hits if n in allowed][:k], r.visited)
    if policy == "walk":
        r = search(graph, q, k, ef, accept=allowed.__contains__)
        return Found([n for _, n in r.hits], r.visited)
    if policy == "guarded":
        if len(allowed) <= k:
            return exact_filtered(graph, q, k, allowed)
        r = search(graph, q, k, ef, accept=allowed.__contains__, visit_limit=len(allowed) + 1)
        if r.complete and len(r.hits) == k:
            return Found([n for _, n in r.hits], r.visited)
        e = exact_filtered(graph, q, k, allowed)
        return Found(e.ids, r.visited + e.work, fallback=True)
    raise ValueError(f"unknown policy {policy!r}")
