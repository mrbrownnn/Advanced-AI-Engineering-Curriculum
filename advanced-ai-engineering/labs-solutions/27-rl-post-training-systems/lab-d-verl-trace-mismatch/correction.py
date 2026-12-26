"""Rollout correction: importance weights, ESS, and binned mismatch (Lesson 27.6). Reference."""
from __future__ import annotations

import numpy as np


def token_is(old_logp, rollout_logp, mask, cap: float | None = None) -> np.ndarray:
    w = np.exp(np.clip(np.asarray(old_logp, float) - np.asarray(rollout_logp, float), -20, 20)) * np.asarray(mask)
    return w if cap is None else np.minimum(w, cap)


def sequence_is(old_logp, rollout_logp, mask, cap: float | None = None) -> np.ndarray:
    w = np.exp(((np.asarray(old_logp, float) - np.asarray(rollout_logp, float)) * np.asarray(mask)).sum(axis=1))
    return w if cap is None else np.minimum(w, cap)


def ess(weights) -> float:
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / (w * w).sum())


def mismatch(old_logp, rollout_logp, mask) -> dict:
    x = (np.asarray(old_logp, float) - np.asarray(rollout_logp, float))[np.asarray(mask, bool)]
    return {"k1": float(-x.mean()), "k3": float((np.expm1(x) - x).mean()), "mean_abs": float(np.abs(x).mean())}


def mismatch_by_bin(old_logp, rollout_logp, mask, edges) -> list[dict]:
    p, m = np.exp(np.asarray(old_logp, float)), np.asarray(mask, bool)
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = m & (p >= lo) & ((p < hi) | (i == len(edges) - 2))
        n = int(sel.sum())
        out.append({"low": lo, "high": hi, "n": n, **(mismatch(old_logp, rollout_logp, sel) if n else
                                                     {"k1": None, "k3": None, "mean_abs": None})})
    return out


def first_minibatch_clip(old_logp, rollout_logp, mask, eps: float, bypass: bool) -> float:
    if not bypass:
        return 0.0
    r = np.exp(np.asarray(old_logp, float) - np.asarray(rollout_logp, float))[np.asarray(mask, bool)]
    return float(((r > 1 + eps) | (r < 1 - eps)).mean())
