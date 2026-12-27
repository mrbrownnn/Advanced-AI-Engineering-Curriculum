"""The CTC objective in log space (Lesson 5.1). You write the TODOs.

`log_probs` is a (T, K) array of natural-log posteriors, K = labels plus blank.
Labels are ints. `blank` is the blank's column index.
"""
from __future__ import annotations

import numpy as np


def collapse(path, blank: int = 0) -> list[int]:
    """Frame labels -> label sequence. Merge adjacent repeats FIRST, then delete blanks."""
    raise NotImplementedError("HINT: a label counts when it is not blank and differs from the frame before it.")


def extend(target, blank: int = 0) -> list[int]:
    """The extended sequence l': a blank before, between and after the labels (length 2U + 1)."""
    raise NotImplementedError("HINT: 'ab' becomes '_ a _ b _'.")


def min_frames(target) -> int:
    """The smallest T for which at least one path collapses to `target`. 0 for an empty target."""
    raise NotImplementedError("HINT: one frame per label, and something extra between equal neighbours.")


def log_likelihood(log_probs, target, blank: int = 0) -> float:
    """ln p(target | x), summed over all paths, by the forward recursion.

    -inf when no path exists. Raises ValueError when `target` contains `blank`.
    An empty target is legal: its only path is all blanks.
    Do not leave log space: products of 1000 posteriors underflow.
    """
    raise NotImplementedError("HINT: write l' down and mark the states that may be entered from two above.")
