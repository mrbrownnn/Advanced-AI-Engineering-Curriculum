"""BREAK: starter/bugged_walk.py has one real bug. It passes once the bug is fixed in place."""
import numpy as np

import bugged_walk as bugged
from helpers import brute
from hnswgraph import allowed_nodes, build_graph, clustered_vectors

HINT = ("HINT: sweep the filter from 50% down to 1% and record recall against exact filtered search, the number "
        "of hits, and the visits. A harder filter should cost more visits. Where does it stop doing so, and what is lost there?")


def test_bugged_walk_under_selective_filters():
    X, Q, *_ = clustered_vectors(n=600, n_queries=25, seed=11)
    g = build_graph(X, bugged.search_layer, M=8)
    for sel in (1.0, 0.5, 0.05, 0.02):
        recs = []
        for i, q in enumerate(Q):
            a = allowed_nodes(X, q, sel, "random", i)
            r = bugged.search_layer([g.entry], 40, g.neighbors(0), g.distance_to(q), a.__contains__)
            hits = [n for _, n in r.hits]
            assert set(hits) <= a, HINT
            truth = brute(X, q, 10, a)
            recs.append(len(set(hits[:10]) & set(truth)) / len(truth))
        assert np.mean(recs) > 0.97, f"filter {sel:.0%}: mean ANN recall@10 {np.mean(recs):.2f} at ef=40. {HINT}"
