"""Exact top-k search over a corpus that is stored in shards. Provided; the BREAK of this lab.

    index = ShardedIndex(corpus, shard_size=300)     # corpus: (N, D), already normalized
    scores, ids = index.search(queries, k=10)        # both (Q, k), best first

Ties: the lower corpus id comes first.
"""
from __future__ import annotations

import numpy as np


class ShardedIndex:
    def __init__(self, corpus, shard_size: int = 300):
        corpus = np.asarray(corpus)
        self.size = len(corpus)
        self.shards = [corpus[i:i + shard_size] for i in range(0, len(corpus), shard_size)]

    def search(self, queries, k: int = 10):
        """Take the best k of every shard, then the best k of those."""
        queries = np.asarray(queries)
        scores, ids = [], []
        for n, shard in enumerate(self.shards):
            s = queries @ shard.T
            top = np.argsort(-s, axis=1, kind="stable")[:, :k]
            scores.append(np.take_along_axis(s, top, axis=1))
            ids.append(top + n * len(shard))
        scores, ids = np.concatenate(scores, axis=1), np.concatenate(ids, axis=1)
        best = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, best, axis=1), np.take_along_axis(ids, best, axis=1)


def recall_at_k(ids, target) -> float:
    """Share of queries whose target id is in their row of `ids`."""
    return float((np.asarray(ids) == np.asarray(target)[:, None]).any(axis=1).mean())
