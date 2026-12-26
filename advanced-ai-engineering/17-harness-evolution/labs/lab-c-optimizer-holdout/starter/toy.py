"""Winner's-curse toys (Lesson 17.4). Toys, not models of an optimizer."""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def expected_max_normal(k: int) -> float:
    """E[max of k independent standard normals], by numerical integration. k >= 1."""
    raise NotImplementedError("HINT: write the density of the maximum, then integrate")


def toy_bias(p: float, m: int, k: int) -> float:
    """Expected optimism (score fraction) of the best of k equal candidates, each
    scored on m independent items with true accuracy p.
    """
    raise NotImplementedError("HINT: Lesson 17.4 step-by-step")


def mean_max_equicorrelated(k: int, rho: float, reps: int, rng) -> float:
    """Monte Carlo mean of the max of k standard normals with pairwise correlation
    rho in [0, 1].
    """
    raise NotImplementedError("HINT: split each error into a shared part and an own part")


def binomial_selection(qualities: list[float], m: int, baseline: float, reps: int, rng) -> dict:
    """Score each candidate on its own m items; keep the best; ties are broken
    uniformly at random.

    Returns {"pick_rate": [fraction of replications each candidate is selected],
             "apparent_gain": mean selected score - baseline,
             "real_gain": mean TRUE quality of the selected - baseline,
             "bias": apparent_gain - real_gain}.
    """
    raise NotImplementedError("HINT: keep the true quality of whoever you select")
