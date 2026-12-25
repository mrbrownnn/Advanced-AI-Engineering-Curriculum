"""Provided plumbing for Lab B. A small synthetic world with known shift causes.

x is one feature, y a binary label, and the deployed model predicts y = 1 when the
value it is SERVED is > 0. About `rare` of the traffic belongs to a rare slice.
Reference world: x ~ Normal(0, 1), P(y = 1 | x) = sigmoid(3x), the same in both slices.
"""
from __future__ import annotations

import numpy as np

FAMILIES = ("cov_stretch", "cov_shrink", "cov_move", "label", "concept", "mixed", "pipeline", "rare_concept")
RARE = 0.05


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sample(family: str, m: float, n: int, seed: int, rare: float = RARE) -> dict:
    """n rows from one shift family at magnitude m (0 = reference).

    cov_stretch   x is scaled by 1 + m; P(y|x) unchanged
    cov_shrink    x is scaled by 1 / (1 + m); P(y|x) unchanged
    cov_move      x + m; P(y|x) unchanged
    label         P(y = 1) falls from 0.5 to 0.5 - 0.4 m; P(x|y) unchanged
    concept       P(y|x) = sigmoid(3 (x - m)); P(x) unchanged
    mixed         the same x values as cov_stretch, with the P(y|x) of concept
    pipeline      the population is unchanged, but serving computes x + m
    rare_concept  in the rare slice only, a label flips with probability m
    """
    if family not in FAMILIES:
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    u, flip, is_rare = rng.random(n), rng.random(n), rng.random(n) < rare
    if family == "label":
        pool = rng.normal(size=8 * n + 100)
        ypool = rng.random(len(pool)) < sigmoid(3 * pool)
        y = u < 0.5 - 0.4 * m
        x = np.where(y, rng.choice(pool[ypool], n), rng.choice(pool[~ypool], n))
        served = x
    else:
        x = {"cov_stretch": x * (1 + m), "mixed": x * (1 + m), "cov_shrink": x / (1 + m),
             "cov_move": x + m}.get(family, x)
        centre = m if family in ("concept", "mixed") else 0.0
        y = u < sigmoid(3 * (x - centre))
        if family == "rare_concept":
            y = np.where(is_rare & (flip < m), ~y, y)
        served = x + m if family == "pipeline" else x
    return {"x": served, "y": y.astype(int), "yhat": (served > 0).astype(int),
            "slice": np.where(is_rare, "rare", "common")}


def make_stream(seed: int, days: int = 360, per_day: int = 400) -> dict:
    """A year of daily batches with 12 planted episodes of 10 days, in random order.

    Returns {"batches": [...], "episodes": [(start, end, family, m), ...]}; end is inclusive.
    Whether an episode is harmful is for you to measure, not for the stream to declare.
    """
    rng = np.random.default_rng(seed)
    kinds = [("cov_stretch", 0.6), ("cov_shrink", 0.6), ("cov_move", 0.8), ("label", 0.7), ("concept", 0.5),
             ("concept", 0.9), ("mixed", 0.6), ("mixed", 0.9), ("pipeline", 0.5), ("pipeline", 0.9),
             ("rare_concept", 0.7), ("cov_stretch", 1.0)]
    order = rng.permutation(len(kinds))
    slot = days // len(kinds)
    episodes = []
    for i, k in enumerate(order):
        start = i * slot + int(rng.integers(0, slot - 10))
        episodes.append((start, start + 9, *kinds[k]))
    active = {d: (f, m) for s, e, f, m in episodes for d in range(s, e + 1)}
    batches = [sample(*active.get(d, ("concept", 0.0)), per_day, int(rng.integers(2**31))) for d in range(days)]
    return {"batches": batches, "episodes": episodes}
