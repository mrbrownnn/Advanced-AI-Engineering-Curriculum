"""Seeded synthetic three-draft UI with position-dependent examination. All data SYNTHETIC.

Plumbing: you do not need to change this file.

Each impression shows 3 of `n_items` drafts in slots 0, 1, 2 (ranks 1, 2, 3). A fixed
production ranker orders them by `relevance + noise`, so slot and quality are tangled.
    P(select draft in slot r) = exam[r] * relevance + trust[r] * (1 - relevance)
Each slot is selected independently.

Swap intervention: a `swap_fraction` of impressions joins the experiment. Each picks a
rank k in {2, 3} at random, then a coin decides whether the drafts ranked 1 and k
trade places. The coin is recorded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    n_items: int = 12
    exam: tuple = (0.90, 0.60, 0.36)
    trust: tuple = (0.0, 0.0, 0.0)
    swap_fraction: float = 0.20
    ranker_noise: float = 0.25
    world_seed: int = 0     # fixes the drafts' true relevance and the ranker


@dataclass(frozen=True)
class Log:
    items: np.ndarray    # (n, 3) int: draft id actually SHOWN in each slot
    clicks: np.ndarray   # (n, 3) int 0/1: selected, per slot
    pair: np.ndarray     # (n,) int: 0 = not in the experiment, else k (2 or 3)
    swapped: np.ndarray  # (n,) bool
    n_items: int


def world(cfg: Config):
    """(true relevance per draft, production ranker score per draft)."""
    rng = np.random.default_rng(cfg.world_seed)
    rel = rng.uniform(0.1, 0.6, cfg.n_items)
    return rel, rel + rng.normal(0, cfg.ranker_noise, cfg.n_items)


def draw(cfg: Config, n: int, rng: np.random.Generator) -> Log:
    rel, score = world(cfg)
    items = np.argsort(rng.random((n, cfg.n_items)), axis=1)[:, :3]
    order = np.argsort(-score[items], axis=1, kind="stable")
    items = np.take_along_axis(items, order, axis=1)
    pair = np.where(rng.random(n) < cfg.swap_fraction, rng.integers(2, 4, n), 0)
    swapped = (pair > 0) & (rng.random(n) < 0.5)
    for k in (2, 3):
        m = swapped & (pair == k)
        items[m, 0], items[m, k - 1] = items[m, k - 1].copy(), items[m, 0].copy()
    r = rel[items]
    p = np.asarray(cfg.exam) * r + np.asarray(cfg.trust) * (1 - r)
    return Log(items, (rng.random((n, 3)) < p).astype(int), pair, swapped, cfg.n_items)
