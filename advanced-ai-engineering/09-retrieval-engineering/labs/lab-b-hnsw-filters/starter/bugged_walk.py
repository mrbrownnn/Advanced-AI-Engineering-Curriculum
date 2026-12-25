"""A complete graph walk with a filter (BREAK). It has ONE real bug.

Same signature and contract as search_layer in hnsw_search.py. It answers every query
and never returns a filtered-out node. Measure it against exact search, then fix it here.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass


@dataclass
class LayerResult:
    hits: list
    visited: int
    complete: bool = True


def search_layer(entry_points, ef, neighbors, dist, accept=None, visit_limit=None) -> LayerResult:
    entry_points = list(dict.fromkeys(entry_points))
    seen = set(entry_points)
    C, W = [], []                       # min-heap (d, node); max-heap (-d, -node)
    for d, n in zip(dist(entry_points).tolist(), entry_points):
        heapq.heappush(C, (d, n))
        if accept is None or accept(n):
            heapq.heappush(W, (-d, -n))
    while len(W) > ef:
        heapq.heappop(W)
    complete = True
    while C:
        d, c = heapq.heappop(C)
        if W and d > -W[0][0]:
            break
        if visit_limit is not None and len(seen) >= visit_limit:
            complete = False
            break
        fresh = [e for e in neighbors(c) if e not in seen]
        if not fresh:
            continue
        seen.update(fresh)
        for de, e in zip(dist(fresh).tolist(), fresh):
            if len(W) < ef or de < -W[0][0]:
                heapq.heappush(C, (de, e))
                if accept is None or accept(e):
                    heapq.heappush(W, (-de, -e))
                    if len(W) > ef:
                        heapq.heappop(W)
    return LayerResult(sorted((-d, -n) for d, n in W), len(seen), complete)
