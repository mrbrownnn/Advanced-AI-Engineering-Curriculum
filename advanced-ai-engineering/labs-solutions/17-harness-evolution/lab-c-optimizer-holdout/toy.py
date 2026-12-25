"""Winner's-curse toys (Lesson 17.4). Toys, not models of an optimizer."""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm


def expected_max_normal(k: int) -> float:
    """E[max of k independent standard normals], by numerical integration. k >= 1."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return quad(lambda z: z * k * norm.pdf(z) * norm.cdf(z) ** (k - 1), -10, 10)[0]


def toy_bias(p: float, m: int, k: int) -> float:
    """Expected optimism (score fraction) of the best of k equal candidates, each
    scored on m independent items with true accuracy p.
    """
    return math.sqrt(p * (1 - p) / m) * expected_max_normal(k)


def mean_max_equicorrelated(k: int, rho: float, reps: int, rng) -> float:
    """Monte Carlo mean of the max of k standard normals with pairwise correlation
    rho in [0, 1].
    """
    common = rng.standard_normal((reps, 1))
    own = rng.standard_normal((reps, k))
    return float((math.sqrt(rho) * common + math.sqrt(1 - rho) * own).max(axis=1).mean())


def binomial_selection(qualities: list[float], m: int, baseline: float, reps: int, rng) -> dict:
    """Score each candidate on its own m items; keep the best; ties are broken
    uniformly at random.

    Returns {"pick_rate": [fraction of replications each candidate is selected],
             "apparent_gain": mean selected score - baseline,
             "real_gain": mean TRUE quality of the selected - baseline,
             "bias": apparent_gain - real_gain}.
    """
    q = np.asarray(qualities, dtype=float)
    scores = rng.binomial(m, q, size=(reps, q.size)) / m
    jitter = rng.random(scores.shape) * (0.5 / m)
    pick = (scores + jitter).argmax(axis=1)
    apparent = float(scores[np.arange(reps), pick].mean() - baseline)
    real = float(q[pick].mean() - baseline)
    return {"pick_rate": (np.bincount(pick, minlength=q.size) / reps).tolist(),
            "apparent_gain": apparent, "real_gain": real, "bias": apparent - real}
