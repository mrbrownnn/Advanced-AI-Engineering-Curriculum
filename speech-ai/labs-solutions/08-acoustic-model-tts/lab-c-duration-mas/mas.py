"""Monotonic alignment search for one utterance (Lesson 8.4)."""
from __future__ import annotations

import numpy as np


def log_likelihood(frames, means, sigmas):
    frames, means = np.asarray(frames, float), np.asarray(means, float)
    sigmas = np.asarray(sigmas, float)[:, None]
    sq = ((means[:, None, :] - frames[None, :, :]) ** 2).sum(-1)
    return -0.5 * sq / sigmas ** 2 - frames.shape[1] * (np.log(sigmas) + 0.5 * np.log(2 * np.pi))


def mas(ll):
    ll = np.asarray(ll, float)
    n, frames = ll.shape
    if frames < n:
        raise ValueError(f"no valid path: {frames} frames for {n} symbols")
    q = np.full((n, frames), -np.inf)
    q[0, 0] = ll[0, 0]
    for j in range(1, frames):
        advance = np.concatenate([[-np.inf], q[:-1, j - 1]])
        q[:, j] = np.maximum(advance, q[:, j - 1]) + ll[:, j]
    durations, i = np.zeros(n, int), n - 1
    for j in range(frames - 1, -1, -1):
        durations[i] += 1
        if j > 0 and i > 0 and q[i - 1, j - 1] >= q[i, j - 1]:
            i -= 1
    return float(q[-1, -1]), durations


def path_score(ll, durations):
    owner = np.repeat(np.arange(len(durations)), durations)
    return float(np.asarray(ll)[owner, np.arange(len(owner))].sum())
