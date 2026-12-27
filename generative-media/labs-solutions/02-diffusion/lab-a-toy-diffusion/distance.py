"""Reference: a distribution distance for point clouds."""
from __future__ import annotations

import numpy as np


def sliced_wasserstein(a, b, directions: int = 64, seed: int = 0) -> float:
    if len(a) != len(b):
        raise ValueError("both clouds need the same number of points")
    angle = np.random.default_rng(seed).uniform(0, np.pi, directions)
    d = np.stack([np.cos(angle), np.sin(angle)])
    return float(np.abs(np.sort(a @ d, axis=0) - np.sort(b @ d, axis=0)).mean())
