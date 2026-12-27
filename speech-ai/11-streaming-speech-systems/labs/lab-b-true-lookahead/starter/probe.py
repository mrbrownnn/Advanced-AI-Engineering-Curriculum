"""Measure what an encoder reads by changing its input (Lesson 11.2). You write the bodies.

`encode` maps a float64 array (T, d_in) to an array (T, d_out). It is a black box: these
functions must work without any knowledge of masks.
"""
from __future__ import annotations

import numpy as np


def change_profile(encode, x: np.ndarray, first: int, seed: int = 0) -> np.ndarray:
    """Add seeded standard normal noise to all frames from `first` on. Return, per output frame,
    the largest absolute change over the output dimensions. Do not modify x."""
    raise NotImplementedError("HINT: two forward passes and one difference.")


def reach_before(encode, x: np.ndarray, first: int, tol: float = 1e-9) -> int:
    """How far before frame `first` the outputs still change: first - (earliest changed output),
    or 0 if no earlier output changes."""
    raise NotImplementedError("HINT: an output counts as changed when its change is above tol.")


def measured_lookahead(encode, x: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Per output frame i: the largest p - i such that changing the frames from p on changes output i.
    Comparable with masks.lookahead_frames."""
    raise NotImplementedError("HINT: move the start of the perturbation through the sequence.")
