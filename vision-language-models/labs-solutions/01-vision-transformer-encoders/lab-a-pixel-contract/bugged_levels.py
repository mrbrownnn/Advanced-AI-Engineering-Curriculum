"""Compares two 8-bit images in levels (0-255), against the bounds of torchvision's own Pillow test."""
from __future__ import annotations

import numpy as np

MEAN_BOUND, MAX_BOUND = 0.5, 15         # CLM-032: mean below 0.5, maximum at most 15


def compare_levels(cand: np.ndarray, gold: np.ndarray) -> dict:
    """cand and gold: uint8 arrays of the same shape."""
    if cand.shape != gold.shape or cand.dtype != np.uint8 or gold.dtype != np.uint8:
        raise ValueError("need two uint8 images of the same shape")
    diff = np.abs(cand.astype(np.int16) - gold.astype(np.int16))
    mean, largest = float(diff.mean()), int(diff.max())
    return {"mean": mean, "max": largest, "rho": float((diff > 0).mean()),
            "within_bounds": mean < MEAN_BOUND and largest <= MAX_BOUND}
