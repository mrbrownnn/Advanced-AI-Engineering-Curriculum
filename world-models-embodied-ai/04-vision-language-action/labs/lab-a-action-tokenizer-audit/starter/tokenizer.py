"""Uniform action bins, one set of bounds per dimension (Lesson WM4.2).

Shapes: `actions` is (steps, D). `lo` and `hi` are (D,). Use the B-equal-bins formula of the
lesson, not the 256-edge layout of the OpenVLA code. (The adapter in this lab uses the latter.)
"""
from __future__ import annotations

import numpy as np


def fit_bounds(train: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) per dimension, in the units of the data.

    method "minmax": smallest and largest value. "percentile": 1st and 99th percentile, with
    linear interpolation (the NumPy default). Any other name raises ValueError.
    A dimension with hi <= lo has no usable bins: raise ValueError and name the dimension.
    """
    raise NotImplementedError("HINT: reduce over steps, not over dimensions. What does a dimension that never moves give?")


def encode(actions, lo, hi, bins: int) -> np.ndarray:
    """Integer tokens in 0..bins-1, same shape as `actions`. Out-of-range values go to the edge bins."""
    raise NotImplementedError("HINT: follow the four reading steps under the formula. Where does a == hi land?")


def decode(tokens, lo, hi, bins: int) -> np.ndarray:
    """The centre of each bin, in the units of `lo` and `hi`."""
    raise NotImplementedError("HINT: a bin centre is half a width above the bin's lower edge.")


def audit(actions: np.ndarray, lo, hi, bins: int) -> dict[str, np.ndarray]:
    """Per-dimension round-trip statistics, each of shape (D,), over ALL rows.

    mean_abs, max_abs: of |decoded - original|.
    signed_mean: mean of (decoded - original). It shows bias that mean_abs hides.
    clip_rate: fraction of values strictly outside [lo, hi]. A value equal to a bound is not clipped.
    """
    raise NotImplementedError("HINT: compare with the original action, not with the clipped one.")
