"""Holdout evaluation of a small classifier for wide tables (many columns, few rows).

Steps: drop constant columns, standardize, screen to the k most predictive columns,
split, fit a nearest-centroid classifier, score. It has been used to report offline
accuracy for several feature sets.
"""
from __future__ import annotations

import numpy as np


def screen(X, y, k: int) -> np.ndarray:
    """Indices of the k columns of X with the largest absolute correlation with y."""
    centred = y - y.mean()
    strength = np.abs(centred @ X) / (np.linalg.norm(X, axis=0) * np.linalg.norm(centred) + 1e-12)
    return np.sort(np.argsort(-strength, kind="stable")[:k])


def holdout_accuracy(X, y, k: int = 10, test_share: float = 0.3, seed: int = 0) -> float:
    """Accuracy on a random holdout of round(test_share * rows) rows. y holds 0 and 1."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    X = X[:, X.std(axis=0) > 0]
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    X = X[:, screen(X, y, k)]
    order = np.random.default_rng(seed).permutation(len(y))
    n_test = round(test_share * len(y))
    test, train = order[:n_test], order[n_test:]
    centroids = np.stack([X[train][y[train] == c].mean(axis=0) for c in (0, 1)])
    distance = ((X[test][:, None, :] - centroids[None]) ** 2).sum(axis=2)
    return float((distance.argmin(axis=1) == y[test]).mean())
