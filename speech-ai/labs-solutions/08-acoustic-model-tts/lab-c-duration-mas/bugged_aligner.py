"""Batched alignment for a training loop. Same recurrence as mas.py, one array for the whole batch."""
from __future__ import annotations

import numpy as np


def pad_batch(matrices):
    """Stack (L_b, T_b) log-likelihood matrices into one zero-padded array, plus both lengths."""
    n = np.array([m.shape[0] for m in matrices])
    t = np.array([m.shape[1] for m in matrices])
    out = np.zeros((len(matrices), n.max(), t.max()))
    for b, m in enumerate(matrices):
        out[b, :n[b], :t[b]] = m
    return out, n, t


def align_batch(matrices) -> list[np.ndarray]:
    """Durations for every utterance of the batch."""
    ll, n, t = pad_batch(matrices)
    if (t < n).any():
        raise ValueError("no valid path: fewer frames than symbols")
    batch, rows, cols = ll.shape
    q = np.full((batch, rows, cols), -np.inf)
    q[:, 0, 0] = ll[:, 0, 0]
    for j in range(1, cols):
        advance = np.concatenate([np.full((batch, 1), -np.inf), q[:, :-1, j - 1]], axis=1)
        q[:, :, j] = np.maximum(advance, q[:, :, j - 1]) + ll[:, :, j]

    durations = np.zeros((batch, rows), int)
    who, i = np.arange(batch), n - 1
    for j in range(cols - 1, -1, -1):
        inside = j < t                      # frames past the end of an utterance belong to no symbol
        durations[who, i] += inside
        if j > 0:
            previous = np.where(i > 0, q[who, np.maximum(i - 1, 0), j - 1], -np.inf)
            i = i - (inside & (i > 0) & (previous >= q[who, i, j - 1]))
    return [durations[b, :n[b]] for b in range(batch)]


def batch_report(matrices) -> dict:
    """What the training loop logs."""
    d = np.concatenate(align_batch(matrices))
    return {"symbols": len(d), "mean_frames": float(d.mean()), "min_frames": int(d.min()), "max_frames": int(d.max())}
