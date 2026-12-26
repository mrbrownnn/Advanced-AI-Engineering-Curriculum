"""Reference: exact dense search under three metrics."""
from __future__ import annotations

import numpy as np


def normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.divide(X, n, out=np.zeros_like(X), where=n > 0)


def similarity(q: np.ndarray, D: np.ndarray, metric: str) -> np.ndarray:
    q, D = np.asarray(q, float), np.asarray(D, float)
    if metric == "ip":
        return D @ q
    if metric == "cosine":
        return normalize(D) @ normalize(q)
    if metric == "l2":
        return -np.linalg.norm(D - q, axis=1)
    raise ValueError(f"unknown metric {metric!r}")


def exact_search(q, D, ids, k: int, metric: str = "cosine") -> list[tuple[str, float]]:
    if not np.any(q):
        return []
    s = similarity(q, D, metric)
    order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]
    return [(ids[i], float(s[i])) for i in order]
