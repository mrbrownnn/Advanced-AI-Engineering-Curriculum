"""Reference: retrieval ranks and metrics with a stated tie rule (Lesson 4.3)."""
from __future__ import annotations

import numpy as np


def paired_ranks(scores) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"one positive per query needs a square matrix, got {scores.shape}")
    return multi_positive_ranks(scores, np.eye(len(scores), dtype=bool))


def multi_positive_ranks(scores, positive) -> np.ndarray:
    scores, positive = np.asarray(scores), np.asarray(positive, bool)
    if not positive.any(axis=1).all():
        raise ValueError("every query needs a positive")
    out = np.empty(len(scores), int)
    for q, (s, pos) in enumerate(zip(scores, positive)):
        neg = np.flatnonzero(~pos)
        out[q] = min(int((s[neg] > s[p]).sum() + (s[neg[neg < p]] == s[p]).sum()) for p in np.flatnonzero(pos))
    return out


def summarize(ranks) -> dict:
    ranks = np.asarray(ranks)
    return {**{f"R@{k}": float((ranks < k).mean()) for k in (1, 5, 10)},
            "median_rank": int(np.floor(np.median(ranks))) + 1, "mean_rank": float(ranks.mean()) + 1}


def tied_queries(scores, positive) -> int:
    scores, positive = np.asarray(scores), np.asarray(positive, bool)
    best = np.where(positive, scores, -np.inf).max(axis=1, keepdims=True)
    return int(((scores == best) & ~positive).any(axis=1).sum())


def _unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cosine_report(image_features, text_features, seed: int = 0) -> dict:
    u, t = _unit(image_features), _unit(text_features)
    n = len(u)
    j = (np.arange(n) + np.random.default_rng(seed).integers(1, n, n)) % n
    three = lambda c: [float(v) for v in np.percentile(c, [5, 50, 95])]  # noqa: E731
    return {"matched": three((u * t).sum(1)), "random": three((u * t[j]).sum(1)),
            "centre_distance": float(np.linalg.norm(u.mean(0) - t.mean(0)))}


def threshold_quality(scores, positive, threshold: float) -> dict:
    said, positive = np.asarray(scores) >= threshold, np.asarray(positive, bool)
    hit = (said & positive).sum()
    return {"precision": float(hit / said.sum()) if said.any() else float("nan"),
            "recall": float(hit / positive.sum())}
