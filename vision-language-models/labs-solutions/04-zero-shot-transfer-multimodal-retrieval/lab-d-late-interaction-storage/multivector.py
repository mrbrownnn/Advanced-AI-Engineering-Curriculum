"""Reference: late interaction and its storage bill (Lessons 4.6 and 4.7)."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def maxsim(q, d) -> float:
    return float((np.asarray(q, float) @ np.asarray(d, float).T).max(axis=1).sum())


def score_matrix(queries, pages) -> np.ndarray:
    starts = np.cumsum([0] + [len(p) for p in pages[:-1]])
    stacked = np.concatenate(pages).T
    return np.stack([np.maximum.reduceat(np.asarray(q) @ stacked, starts, axis=1).sum(axis=0) for q in queries])


def length_normalized(raw, queries) -> np.ndarray:
    n = np.array([np.any(q, axis=1).sum() for q in queries])
    return np.asarray(raw) / n[:, None]


def strip_padding(vectors) -> np.ndarray:
    vectors = np.asarray(vectors)
    return vectors[np.any(vectors, axis=1)]


def pool_vectors(vectors, factor: int) -> np.ndarray:
    v = np.asarray(vectors, float)
    if not np.any(v, axis=1).all():
        raise ValueError("strip the zero padding before pooling")
    if factor == 1 or len(v) < 2:
        return v
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    tree = linkage(1 - u @ u.T, method="ward", metric="euclidean")
    label = fcluster(tree, max(len(v) // factor, 1), criterion="maxclust")
    means = np.stack([v[label == c].mean(axis=0) for c in np.unique(label)])
    return means / np.linalg.norm(means, axis=1, keepdims=True)


def page_bytes(n_vectors: int, dim: int, bits: int = 16) -> float:
    return n_vectors * dim * bits / 8


def index_gib(bytes_per_page: float, pages: float) -> float:
    return bytes_per_page * pages / 2**30


def ndcg_at_5(scores, target) -> np.ndarray:
    scores, target = np.asarray(scores), np.asarray(target)
    pos = scores[np.arange(len(target)), target][:, None]
    lower = np.arange(scores.shape[1])[None] < target[:, None]
    rank = ((scores > pos) | ((scores == pos) & lower)).sum(axis=1)
    return np.where(rank < 5, 1 / np.log2(rank + 2), 0.0)
