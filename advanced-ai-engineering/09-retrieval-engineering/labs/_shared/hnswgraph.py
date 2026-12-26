"""HNSW graph storage and construction, plus vector workloads. Plumbing, not an exercise.

The graph calls the `search_layer` function you pass in, both to build and to search.
A small Python teaching index: work is counted in distance evaluations, not in time.
"""
from __future__ import annotations

import math

import numpy as np


class HNSWGraph:
    """Layered proximity graph. Node ids are 0, 1, 2, ... in insertion order.

    Public state: vectors, levels, links[level][node] -> list of nodes, entry (node or
    None), top (highest level), build_visits (distance evaluations spent on inserts).
    """

    def __init__(self, dim, search_layer, M=8, ef_construction=60, seed=0):
        self.dim, self.M, self.ef_construction = dim, M, ef_construction
        self._search_layer = search_layer
        self._rng = np.random.default_rng(seed)
        self._X = np.zeros((64, dim))
        self.levels: list[int] = []
        self.links: list[dict[int, list[int]]] = []
        self.entry: int | None = None
        self.build_visits = 0

    def __len__(self):
        return len(self.levels)

    @property
    def top(self) -> int:
        return len(self.links) - 1

    @property
    def vectors(self) -> np.ndarray:
        return self._X[:len(self)]

    def neighbors(self, level):
        """Function node -> list of its neighbours on `level`."""
        return self.links[level].__getitem__

    def distance_to(self, q):
        """Function list of nodes -> array of Euclidean distances to q."""
        q = np.asarray(q, float)

        def dist(nodes):
            d = self._X[nodes] - q
            return np.sqrt(np.einsum("ij,ij->i", d, d))
        return dist

    def memory_bytes(self) -> int:
        """Assumed layout: float32 vectors and one 4-byte id per link. Not process memory."""
        return 4 * self.dim * len(self) + 4 * sum(len(v) for lv in self.links for v in lv.values())

    def _select(self, cand, m):
        """Keep near candidates that are not closer to an already kept one (diversity rule);
        fill up with the nearest rejected ones."""
        cand = sorted(cand)
        kept, rest = [], []
        for d, c in cand:
            if len(kept) == m:
                break
            if kept and np.min(np.linalg.norm(self._X[[k for _, k in kept]] - self._X[c], axis=1)) < d:
                rest.append((d, c))
            else:
                kept.append((d, c))
        return [c for _, c in (kept + rest)[:m]]

    def insert(self, vector) -> int:
        node = len(self)
        if node == len(self._X):
            self._X = np.vstack([self._X, np.zeros_like(self._X)])
        self._X[node] = vector
        level = int(-math.log(1.0 - self._rng.random()) / math.log(self.M))
        self.levels.append(level)
        old_top, entry = self.top, self.entry
        while self.top < level:
            self.links.append({})
        for lv in range(level + 1):
            self.links[lv][node] = []
        if entry is None:
            self.entry = node
            return node
        dist = self.distance_to(vector)
        eps = [entry]
        for lv in range(old_top, -1, -1):
            r = self._search_layer(eps, 1 if lv > level else self.ef_construction, self.neighbors(lv), dist)
            self.build_visits += r.visited
            eps = [n for _, n in r.hits]
            if lv > level:
                continue
            cap = 2 * self.M if lv == 0 else self.M
            for nb in self._select(r.hits, self.M):
                self.links[lv][node].append(nb)
                back = self.links[lv][nb]
                back.append(node)
                if len(back) > cap:
                    d = self.distance_to(self._X[nb])(back)
                    self.links[lv][nb] = self._select(list(zip(d.tolist(), back)), cap)
        if level > old_top:
            self.entry = node
        return node


def build_graph(X, search_layer, **kw) -> HNSWGraph:
    g = HNSWGraph(X.shape[1], search_layer, **kw)
    for v in X:
        g.insert(v)
    return g


def clustered_vectors(n=2000, n_queries=60, dim=16, clusters=20, encoder_noise=0.35, seed=0):
    """Returns (X, Q, cluster_of_X, cluster_of_Q, relevant).

    Hidden "meaning" vectors form clusters. The encoder sees them with added noise, so the
    10 nearest by meaning (`relevant`, one set per query) differ from the 10 nearest by X.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim)) * 1.5
    cx, cq = rng.integers(clusters, size=n), rng.integers(clusters, size=n_queries)
    Zx = centers[cx] + rng.normal(size=(n, dim))
    Zq = centers[cq] + rng.normal(size=(n_queries, dim))
    relevant = [set(np.argsort(np.linalg.norm(Zx - z, axis=1), kind="stable")[:10].tolist()) for z in Zq]
    X = Zx + encoder_noise * rng.normal(size=Zx.shape)
    Q = Zq + encoder_noise * rng.normal(size=Zq.shape)
    return X, Q, cx, cq, relevant


def allowed_nodes(X, q, selectivity, correlation, seed) -> set[int]:
    """A filter that admits round(selectivity * n) nodes.

    correlation "random": unrelated to the vectors. "near": the admitted nodes surround the
    query. "far": the admitted nodes are a group far away from the query.
    """
    n, m = len(X), max(1, round(selectivity * len(X)))
    rng = np.random.default_rng(seed)
    if correlation == "random":
        return set(rng.choice(n, m, replace=False).tolist())
    order = np.argsort(np.linalg.norm(X - q, axis=1), kind="stable")
    anchor = order[0] if correlation == "near" else order[int(rng.integers(int(0.9 * n), n))]
    return set(np.argsort(np.linalg.norm(X - X[anchor], axis=1), kind="stable")[:m].tolist())
