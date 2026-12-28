"""Reference: zero-shot classifiers from prompt embeddings (Lessons 4.1 and 4.2)."""
from __future__ import annotations

import numpy as np


def _unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def class_vectors(t, renormalize: bool = True) -> np.ndarray:
    mean = _unit(t).mean(axis=1)
    return _unit(mean) if renormalize else mean


def probabilities(scores, scale: float) -> np.ndarray:
    z = scale * np.asarray(scores, float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def probability_ensemble(u, t, scale: float) -> np.ndarray:
    cos = np.einsum("nd,cmd->nmc", u, _unit(t))
    return probabilities(cos, scale).mean(axis=1)


def descriptor_scores(u, prompts) -> np.ndarray:
    return np.stack([(np.asarray(u) @ _unit(p).T).mean(axis=1) for p in prompts], axis=1)


def topk_hits(scores, labels, k: int = 1) -> np.ndarray:
    scores, labels = np.asarray(scores), np.asarray(labels)
    true = scores[np.arange(len(labels)), labels][:, None]
    lower = np.arange(scores.shape[1])[None] < labels[:, None]
    rank = ((scores > true) | ((scores == true) & lower)).sum(axis=1)
    return (rank < k).astype(int)


def paired_interval(hits_a, hits_b, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = np.asarray(hits_a, float) - np.asarray(hits_b, float)
    rng = np.random.default_rng(seed)
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(d.mean()), float(low), float(high)


def fit_thresholds(scores, present) -> np.ndarray:
    scores, present = np.asarray(scores, float), np.asarray(present, bool)
    out = np.full(scores.shape[1], np.inf)
    for c in range(scores.shape[1]):
        best = 0.0
        for cut in np.unique(scores[:, c])[::-1]:
            said = scores[:, c] >= cut
            f1 = 2 * (said & present[:, c]).sum() / (said.sum() + present[:, c].sum())
            if f1 > best:
                best, out[c] = f1, cut
    return out
