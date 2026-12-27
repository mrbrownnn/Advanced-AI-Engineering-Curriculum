"""Reference: clustering turns, and the error it causes (Lesson 7.4)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def ahc(x, threshold=None, n_clusters=None):
    if (threshold is None) == (n_clusters is None):
        raise ValueError("give exactly one of threshold and n_clusters")
    x = np.asarray(x, float)
    members, centroids = [[i] for i in range(len(x))], x.copy()
    while len(members) > max(1, n_clusters or 1):
        d = np.linalg.norm(centroids[:, None] - centroids[None], axis=2)
        np.fill_diagonal(d, np.inf)
        a, b = sorted(np.unravel_index(np.argmin(d), d.shape))
        if threshold is not None and d[a, b] > threshold:
            break
        members[a] += members.pop(b)
        centroids = np.delete(centroids, b, axis=0)
        centroids[a] = x[members[a]].mean(axis=0)
    labels = np.empty(len(x), int)
    for k, m in enumerate(sorted(members, key=min)):
        labels[m] = k
    return labels


def identity_errors(ref, hyp, seconds):
    ref, hyp = np.asarray(ref), np.asarray(hyp)
    shared = np.zeros((hyp.max() + 1, ref.max() + 1))
    np.add.at(shared, (hyp, ref), seconds)
    name = np.full(len(shared), -1)
    rows, cols = linear_sum_assignment(-shared)
    name[rows] = cols
    return name[hyp] != ref


def confusion(ref, hyp, seconds):
    seconds = np.asarray(seconds, float)
    return float(seconds[identity_errors(ref, hyp, seconds)].sum() / seconds.sum())


def error_shares(wrong, seconds, groups):
    seconds, wrong = np.asarray(seconds, float), np.asarray(wrong, bool)
    bad = seconds[wrong].sum()
    return {k: (float(seconds[wrong & g].sum() / bad) if bad else 0.0, float(seconds[g].sum() / seconds.sum()))
            for k, g in groups.items()}
