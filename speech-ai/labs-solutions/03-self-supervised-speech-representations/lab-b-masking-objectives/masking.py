"""Span masking and its two conventions (Lesson 3.3). You write this file.

p          probability that a frame starts a span (the convention of the papers)
mask_prob  the library value; it is not a per-frame masking probability
M          span length in frames; T is the number of frames in the utterance
"""
from __future__ import annotations

import numpy as np


def to_mask_prob(p: float, M: int) -> float:
    """Library value for a paper's start probability."""
    return p * M


def to_start_prob(mask_prob: float, M: int) -> float:
    """Start probability for a library value."""
    return mask_prob / M


def expected_fraction(p: float, M: int) -> float:
    """Expected share of masked frames when starts are independent; utterance edges ignored."""
    return 1 - (1 - p) ** M


def sample_mask(rng: np.random.Generator, T: int, mask_prob: float, M: int) -> np.ndarray:
    """Boolean mask of length T; True means masked.

    Number of spans: mask_prob * T / M, rounded down or up at random so that its mean is
    exact, using one rng.random(). It is capped at the number of possible starts. Starts are
    distinct positions where a whole span fits. Spans may overlap. If T < M, mask nothing.
    """
    mask = np.zeros(T, dtype=bool)
    places = T - M + 1
    if places < 1:
        return mask
    spans = min(int(mask_prob * T / M + rng.random()), places)
    for start in rng.choice(places, size=spans, replace=False):
        mask[start:start + M] = True
    return mask


def span_lengths(mask: np.ndarray) -> list[int]:
    """Lengths of the maximal runs of True, in order. Overlapping spans count as one run."""
    edges = np.diff(np.concatenate([[0], np.asarray(mask, dtype=int), [0]]))
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).tolist()
