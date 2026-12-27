"""Decision rules and rates for a frame-level watermark detector (Lesson 10.6). You write the TODOs.

`scores` is a 1-D array with one detector score in [0, 1] per frame. A frame is flagged when
its score is strictly above the detection threshold.
"""
from __future__ import annotations

import math

import numpy as np


def flagged_fraction(scores, threshold: float = 0.5) -> float:
    """The library's detect_prob: share of flagged frames. 0 for an empty clip."""
    raise NotImplementedError("HINT: strictly above the threshold, divided by all frames.")


def islands(scores, threshold: float = 0.5, max_gap: int = 1, min_flagged: int = 5) -> list[tuple[int, int]]:
    """Flagged regions as [start, end) frame pairs, in order.

    Two flagged frames belong to one region when at most max_gap unflagged frames lie between
    them. Drop regions with fewer than min_flagged flagged frames. A region starts and ends
    on a flagged frame.
    """
    raise NotImplementedError("HINT: walk over the flagged frames only and look at the distance to the previous one.")


def calibrate(clean_values, target_fpr: float) -> float:
    """Smallest observed value t such that the rule `value > t` flags at most target_fpr of
    the clean values. t must be one of the clean values.
    """
    raise NotImplementedError("HINT: sort. How many clean values may stay above t?")


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, clipped to [0, 1]. (0, 1) when n = 0."""
    raise NotImplementedError("HINT: centre and half width both depend on n. Check that 0 hits do not give a zero-width interval.")


def attribute(message, registry: dict[str, tuple], max_errors: int) -> str | None:
    """ID whose registered message is nearest in Hamming distance, or None.

    None when the nearest message is more than max_errors bits away, or when two IDs are
    equally near: a guess between two customers is not an attribution.
    """
    raise NotImplementedError("HINT: sort by distance, then look at the first two.")


def chance_match(bits: int, registered: int, max_errors: int = 0) -> float:
    """Probability that a random message lies within max_errors bits of at least one of
    `registered` independent random messages."""
    raise NotImplementedError("HINT: first one ID, then the complement of missing all of them.")
