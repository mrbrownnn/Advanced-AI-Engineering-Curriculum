"""Percentile bootstrap over images, shared by the Module 10 labs. Not part of any exercise."""
from __future__ import annotations

import numpy as np


def bootstrap_images(n_images: int, stat, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% interval of stat(index), where index is a resample (with repeats) of the image numbers."""
    rng = np.random.default_rng(seed)
    draws = [stat(rng.integers(0, n_images, n_images)) for _ in range(n_boot)]
    return tuple(round(float(x), 5) for x in np.percentile(draws, [2.5, 97.5]))
