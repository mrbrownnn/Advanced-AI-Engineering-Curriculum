"""Span masking and its two conventions (Lesson 3.3). You write this file.

p          probability that a frame starts a span (the convention of the papers)
mask_prob  the library value; it is not a per-frame masking probability
M          span length in frames; T is the number of frames in the utterance
"""
from __future__ import annotations

import numpy as np


def to_mask_prob(p: float, M: int) -> float:
    """Library value for a paper's start probability."""
    raise NotImplementedError("HINT: Lesson 3.3 maps 0.065 with spans of 10 to 0.65.")


def to_start_prob(mask_prob: float, M: int) -> float:
    """Start probability for a library value."""
    raise NotImplementedError("HINT: invert the other conversion.")


def expected_fraction(p: float, M: int) -> float:
    """Expected share of masked frames when starts are independent; utterance edges ignored."""
    raise NotImplementedError("HINT: a frame survives only if none of the M positions that could cover it is a start.")


def sample_mask(rng: np.random.Generator, T: int, mask_prob: float, M: int) -> np.ndarray:
    """Boolean mask of length T; True means masked.

    Number of spans: mask_prob * T / M, rounded down or up at random so that its mean is
    exact, using one rng.random(). It is capped at the number of possible starts. Starts are
    distinct positions where a whole span fits. Spans may overlap. If T < M, mask nothing.
    """
    raise NotImplementedError("HINT: adding a uniform number before truncation gives the right mean. Then draw starts without replacement.")


def span_lengths(mask: np.ndarray) -> list[int]:
    """Lengths of the maximal runs of True, in order. Overlapping spans count as one run."""
    raise NotImplementedError("HINT: a run starts where the mask rises and ends where it falls. Do not lose a run at the edge.")
