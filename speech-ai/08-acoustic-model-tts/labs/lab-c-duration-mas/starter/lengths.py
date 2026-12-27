"""Three pinned rules from predicted log-durations to frames (Lessons 8.3-8.5). You write them.

Each rule takes one sentence (a 1-D array of log-durations) and a length control, and returns an
integer array: the frames that each symbol really gets. Use float64.
"""
from __future__ import annotations

import numpy as np


def fs2_frames(log_d, control: float = 1.0) -> np.ndarray:
    """FastSpeech 2: log_d predicts log(d + 1). Round (half to even, np.round), scale, then truncate."""
    raise NotImplementedError("HINT: the order of rounding and scaling is the lesson.")


def vits_frames(log_w, scale: float = 1.0) -> np.ndarray:
    """VITS: log_w is a plain log-duration. Scale, then round up."""
    raise NotImplementedError("HINT: there is no -1 here.")


def matcha_frames(log_w, scale: float = 1.0) -> np.ndarray:
    """Matcha: round up, scale, then build the path from the cumulative sums.

    The total is the truncated sum, at least 1. Symbol k covers the frames f with
    end[k-1] <= f < end[k] and f < total, where end is the cumulative sum.
    Round the cumulative sums to 9 decimals first, so that 0.1 + 0.2 does not count as more than 0.3.
    """
    raise NotImplementedError("HINT: how many whole frames f = 0, 1, 2, ... lie below 16.8?")


def achieved_ratio(rule, sentences, control: float) -> float:
    """Total frames at `control` over total frames at 1.0, over all sentences together."""
    raise NotImplementedError("HINT: a ratio of sums.")


def zero_share(rule, sentences, control: float) -> float:
    """Share of all symbols that get no frame."""
    raise NotImplementedError("HINT: the denominator is symbols, not sentences.")
