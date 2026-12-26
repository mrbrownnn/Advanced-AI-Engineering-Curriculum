"""Reference: top-k routing with a node limit (Lesson 24.4)."""
from __future__ import annotations

import numpy as np


def _top(values, n):
    """Indices of the n largest entries along the last axis, in no particular order."""
    return np.argpartition(-values, n - 1, axis=-1)[..., :n]


def choose_experts(scores: np.ndarray, on_node: np.ndarray, k: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
    tokens, nodes = len(scores), len(on_node)
    if limit >= nodes:
        return _top(scores, k), np.ones((tokens, nodes), bool)
    q = -(-k // limit)
    if on_node.sum(axis=1).min() < q:
        raise ValueError(f"a node holds fewer than {q} experts")
    value = np.empty((tokens, nodes))
    for n in range(nodes):
        held = scores[:, on_node[n]]
        value[:, n] = np.take_along_axis(held, _top(held, q), axis=1).sum(axis=1)
    allowed = np.zeros((tokens, nodes), bool)
    np.put_along_axis(allowed, _top(value, limit), True, axis=1)
    reachable = allowed.astype(int) @ on_node.astype(int) > 0
    return _top(np.where(reachable, scores, -np.inf), k), allowed
