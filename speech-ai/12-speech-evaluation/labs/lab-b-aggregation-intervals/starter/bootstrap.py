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
    raise NotImplementedError("HINT: draw units first. Then give every utterance the count of its unit.")


def replicates_of(errors, words, w) -> np.ndarray:
    """Pooled WER of every replicate: one value per row of w."""
    raise NotImplementedError("HINT: weighted errors over weighted words. This is a matrix product.")


def percentile_interval(values, level: float = 0.95) -> tuple[float, float]:
    """Nearest-rank ends: sorted values at ranks ceil(a B) and ceil((1 - a) B), a = (1 - level) / 2."""
    raise NotImplementedError("HINT: with 1000 sorted values the ends are the 25th and the 975th.")


def wer_interval(errors, words, w) -> tuple[float, float, float]:
    """(pooled WER of the data, low, high)."""
    raise NotImplementedError("HINT: the point estimate comes from the data, not from the replicates.")


def difference_interval(errors_a, errors_b, words, w_a, w_b) -> tuple[float, float, float]:
    """(pooled WER(B) - WER(A), low, high). Pass the same array twice for a paired interval,
    and two arrays from different seeds to see what losing the pairing costs."""
    raise NotImplementedError("HINT: subtract inside each replicate, then sort.")
