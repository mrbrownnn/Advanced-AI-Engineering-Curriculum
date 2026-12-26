import functools
import json
import pathlib

import numpy as np

import hnsw_search
from hnswgraph import build_graph, clustered_vectors

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson93.json").read_text())
NAMES = sorted(FIX["points"])                      # graph nodes are integers: A=0, B=1, ...
P = [FIX["points"][n] for n in NAMES]
ADJ = {i: [NAMES.index(e.replace(n, "")) for e in sorted(FIX["edges"]) if n in e] for i, n in enumerate(NAMES)}


def walk(fn, q, ef, accept=None, visit_limit=None, start=("A",)):
    """Run a layer search on the README graph. Returns (names, visited, complete, scored nodes)."""
    scored = []

    def dist(nodes):
        scored.extend(nodes)
        return np.array([np.hypot(P[n][0] - q[0], P[n][1] - q[1]) for n in nodes])
    ok = None if accept is None else (lambda i: accept(NAMES[i]))
    r = fn([NAMES.index(n) for n in start], ef, ADJ.__getitem__, dist, ok, visit_limit)
    return [NAMES[n] for _, n in r.hits], r.visited, r.complete, [NAMES[n] for n in scored]


@functools.lru_cache(maxsize=None)
def world(n=800, M=8):
    X, Q, *_ = clustered_vectors(n=n, n_queries=25, seed=5)
    return build_graph(X, hnsw_search.search_layer, M=M), X, Q


def brute(X, q, k, allowed=None):
    nodes = sorted(range(len(X)) if allowed is None else allowed)
    d = np.linalg.norm(X[nodes] - q, axis=1)
    return [nodes[i] for i in np.lexsort((nodes, d))[:k]]
