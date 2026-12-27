"""A distribution distance for point clouds. You write this file."""
from __future__ import annotations

import numpy as np


def sliced_wasserstein(a, b, directions: int = 64, seed: int = 0) -> float:
    """Sliced 1-Wasserstein distance between two [N, 2] clouds, in data units.

    Draw `directions` random unit vectors from default_rng(seed). Along each one, project
    both clouds. For equal-sized 1-D samples the Wasserstein distance is the mean absolute
    gap between order statistics. Return the mean over directions. Use the same directions
    for a and b. Raise ValueError if the clouds have different sizes.
    """
    raise NotImplementedError("HINT: pair the k-th smallest of one cloud with the k-th smallest of the other.")
