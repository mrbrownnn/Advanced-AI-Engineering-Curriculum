"""Utterance, speaker and paired bootstrap (Lesson 12.3). You write the bodies.

One idea carries all three. A replicate is a row of integer WEIGHTS: how many times each
utterance is in the resample. The resampling unit decides which rows are possible, and pairing
means that both systems use the same rows.
"""
from __future__ import annotations

import math

import numpy as np


def weights(groups, replicates: int = 1000, seed: int = 0) -> np.ndarray:
    """Integer array [replicates, len(groups)].

    groups[i] is the resampling unit of utterance i. With G distinct units, each replicate draws
    G units with replacement; a unit drawn k times gives every one of its utterances weight k.
    Pass np.arange(n) for an utterance bootstrap and the speaker ids for a speaker bootstrap.
    """
    ids, inverse = np.unique(np.asarray(groups), return_inverse=True)
    g = len(ids)
    drawn = np.random.default_rng(seed).integers(g, size=(replicates, g))
    flat = np.bincount((drawn + g * np.arange(replicates)[:, None]).ravel(), minlength=g * replicates)
    return flat.reshape(replicates, g)[:, inverse]


def replicates_of(errors, words, w) -> np.ndarray:
    """Pooled WER of every replicate: one value per row of w."""
    return (w @ np.asarray(errors)) / (w @ np.asarray(words))


def percentile_interval(values, level: float = 0.95) -> tuple[float, float]:
    """Nearest-rank ends: sorted values at ranks ceil(a B) and ceil((1 - a) B), a = (1 - level) / 2."""
    values = np.sort(values)
    a = (1 - level) / 2
    lo, hi = (max(1, math.ceil(round(q * len(values), 9))) - 1 for q in (a, 1 - a))
    return float(values[lo]), float(values[hi])


def wer_interval(errors, words, w) -> tuple[float, float, float]:
    """(pooled WER of the data, low, high)."""
    return (float(np.sum(errors) / np.sum(words)), *percentile_interval(replicates_of(errors, words, w)))


def difference_interval(errors_a, errors_b, words, w_a, w_b) -> tuple[float, float, float]:
    """(pooled WER(B) - WER(A), low, high). Pass the same array twice for a paired interval,
    and two arrays from different seeds to see what losing the pairing costs."""
    reps = replicates_of(errors_b, words, w_b) - replicates_of(errors_a, words, w_a)
    return (float((np.sum(errors_b) - np.sum(errors_a)) / np.sum(words)), *percentile_interval(reps))
