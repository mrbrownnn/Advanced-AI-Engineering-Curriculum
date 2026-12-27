"""Paired evaluation of re-synthesized clips. You write the TODOs."""
from __future__ import annotations

import numpy as np


def mel_l1(x: np.ndarray, y: np.ndarray, contract) -> float:
    """Mean absolute log-mel difference under ONE contract, over the frames both signals have."""
    raise NotImplementedError("HINT: reuse log_mel from Lab B. Whose extractor is the ruler?")


def log_f0_rmse(f0_ref: np.ndarray, f0_out: np.ndarray) -> float:
    """RMSE of natural-log f0 over frames voiced in BOTH tracks (0 = unvoiced). NaN when there are none."""
    raise NotImplementedError("HINT: an unvoiced frame has no pitch. It belongs in the next metric.")


def voicing_error(f0_ref: np.ndarray, f0_out: np.ndarray) -> float:
    """Fraction of all frames where exactly one track is voiced."""
    raise NotImplementedError("HINT: count both kinds of mistake.")


def paired_interval(a, b, groups, seed: int = 0) -> tuple[float, float, float]:
    """(mean of b - a, low, high): 95% percentile bootstrap with 1000 resamples.

    a[i] and b[i] are the same clip under two conditions. groups[i] is its speaker. Clips of one
    speaker are not independent: resample speakers and keep all their clips.
    """
    raise NotImplementedError("HINT: take the difference inside each clip before you resample anything.")
