"""Monotonic alignment search for one utterance (Lesson 8.4). You write the TODOs."""
from __future__ import annotations

import numpy as np


def log_likelihood(frames, means, sigmas) -> np.ndarray:
    """(L, T) log-density of each frame under each symbol's Gaussian.

    frames: (T, D). means: (L, D). sigmas: (L,), one standard deviation per symbol for all D dimensions.
    Keep the normalizing terms: symbols may have different sigmas.
    """
    raise NotImplementedError("HINT: the sum over D of a one-dimensional Gaussian log-density.")


def mas(ll) -> tuple[float, np.ndarray]:
    """(best total score, integer durations) for an (L, T) matrix.

    Every symbol gets at least one frame, in order. When starting the symbol and continuing it
    score the same, start it (as in the module's reference code). ValueError when T < L.
    """
    raise NotImplementedError("HINT: fill the table of Lesson 8.4, then walk back through the same comparison.")


def path_score(ll, durations) -> float:
    """Total score of a given alignment. Works for any durations that sum to T."""
    raise NotImplementedError("HINT: which symbol owns frame j?")
