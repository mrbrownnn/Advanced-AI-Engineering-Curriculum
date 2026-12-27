"""Linear probes on codes, honest splits, a floor, and paired intervals. NumPy only."""
from __future__ import annotations

import numpy as np


def one_hot(codes, size):
    n, q = codes.shape
    out = np.zeros((n, q * size))
    out[np.arange(n)[:, None], codes + np.arange(q) * size] = 1
    return out


def histograms(codes, groups, size):
    ids = np.unique(groups)
    x = one_hot(codes, size)
    return ids, np.stack([x[groups == g].mean(0) for g in ids])


def split_groups(groups, held_out, rng):
    ids = np.unique(groups)
    n = min(max(round(held_out * len(ids)), 1), len(ids) - 1)
    return np.isin(groups, rng.permutation(ids)[:n])


def fit_probe(x, y, classes, ridge=1.0):
    x = np.hstack([x, np.ones((len(x), 1))])
    penalty = np.full(x.shape[1], float(ridge))
    penalty[-1] = 0
    return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ np.eye(classes)[y])


def predict(weights, x):
    return (x @ weights[:-1] + weights[-1]).argmax(1)


def shuffled(codes, rng):
    return codes[rng.permutation(len(codes))]


def paired_interval(a, b, groups, rng, draws=1000):
    diff = np.asarray(a, float) - np.asarray(b, float)
    ids, where = np.unique(groups, return_inverse=True)
    total, count = np.bincount(where, diff), np.bincount(where)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    stats = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
