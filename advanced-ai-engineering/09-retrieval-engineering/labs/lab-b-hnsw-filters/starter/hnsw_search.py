"""HNSW layer search and descent (Lesson 9.3). Fill the TODOs.

`labs/_shared/hnswgraph.py` stores and builds the graph. It calls your search_layer
for every insert, so nothing can be built until search_layer works.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LayerResult:
    hits: list              # [(distance, node)], nearest first, at most ef
    visited: int            # nodes whose distance was computed, entry points included
    complete: bool = True   # False only when visit_limit cut the walk short


def search_layer(entry_points, ef, neighbors, dist, accept=None, visit_limit=None) -> LayerResult:
    """Walk one layer and return the best ef accepted nodes.

    entry_points: nodes to start from. neighbors(node) -> list of nodes.
    dist(list of nodes) -> array of distances to the query. Call it at most once per node:
        a call is the unit of work. Score all unvisited neighbours of a node together.
    accept(node) -> bool, or None for no filter. A node that is not accepted can still be
        walked through (it stays on the frontier), but it is never a hit. This is the
        Lucene behaviour described in Lesson 9.3.
    visit_limit: before expanding the next node, give up if this many nodes were already
        visited. Return what you have with complete=False.

    Without a filter this is the loop in the Lesson 9.3 diagram. With a filter, decide for
    yourself what each comparison against the result set means, and write it in report.md.
    Tie order inside hits: ascending node id.
    """
    raise NotImplementedError("HINT: three structures: visited, frontier (nearest first), results (farthest first)")


def search(graph, q, k, ef, accept=None, visit_limit=None) -> LayerResult:
    """Full search: descend from graph.entry on level graph.top to level 1 with ef=1 and no
    filter, using each level's best node as the next entry point. Then search level 0 with
    max(ef, k) and the filter. Return at most k hits.

    visited counts all levels. visit_limit covers the whole search. An empty graph
    (graph.entry is None) returns no hits.
    """
    raise NotImplementedError("HINT: graph.neighbors(level) and graph.distance_to(q) give you both functions")
