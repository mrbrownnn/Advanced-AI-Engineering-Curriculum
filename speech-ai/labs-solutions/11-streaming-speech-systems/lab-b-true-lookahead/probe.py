"""Measure what an encoder reads by changing its input (Lesson 11.2). Reference."""
from __future__ import annotations

import numpy as np


def change_profile(encode, x, first, seed=0):
    y = np.array(x, copy=True)
    y[first:] += np.random.default_rng(seed).standard_normal(y[first:].shape)
    return np.abs(encode(y) - encode(x)).max(axis=1)


def reach_before(encode, x, first, tol=1e-9):
    changed = np.flatnonzero(change_profile(encode, x, first) > tol)
    return max(0, first - int(changed[0])) if len(changed) else 0


def measured_lookahead(encode, x, tol=1e-9):
    size, out = len(x), np.zeros(len(x), dtype=int)
    for first in range(1, size):
        changed = change_profile(encode, x, first)[:first] > tol
        out[:first][changed] = first - np.flatnonzero(changed)
    return out
