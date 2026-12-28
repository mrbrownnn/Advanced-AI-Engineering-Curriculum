"""Reference: which top-k sets can one vector per document realize? (Lesson 4.5)."""
from __future__ import annotations

import itertools

import numpy as np


def all_sets(n: int, k: int) -> np.ndarray:
    return np.array(list(itertools.combinations(range(n), k)))


def _member(sets, n):
    m = np.zeros((len(sets), n), bool)
    np.put_along_axis(m, np.asarray(sets), True, axis=1)
    return m


def margins(queries, docs, sets) -> np.ndarray:
    s = np.asarray(queries) @ np.asarray(docs).T
    m = _member(sets, s.shape[1])
    return np.where(m, s, np.inf).min(1) - np.where(m, -np.inf, s).max(1)


def realized_share(queries, docs, sets) -> float:
    return float((margins(queries, docs, sets) > 0).mean())


def curve_solution(n: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(-1, 1, n)
    a, b = x[all_sets(n, 2)].T
    s, p = a + b, a * b
    # -(x^2 - s x + p)^2 = -x^4 + 2 s x^3 - (s^2 + 2 p) x^2 + 2 s p x - p^2
    return np.stack([2 * s * p, -(s * s + 2 * p), 2 * s, -np.ones_like(s)], 1), np.stack([x, x**2, x**3, x**4], 1)


def set_loss(queries, docs, sets):
    import torch
    s = queries @ docs.T
    m = torch.as_tensor(_member(sets, s.shape[1]))
    inside = torch.logsumexp((-s).masked_fill(~m, -torch.inf), 1)
    outside = torch.logsumexp(s.masked_fill(m, -torch.inf), 1)
    return torch.nn.functional.softplus(inside + outside).mean()
