"""Plumbing for Lab C: fixture loading and seeded synthetic clustered data."""
from __future__ import annotations

import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CONTRACT = {"epsilon": 0.05, "critical_slices": {"T4": 0.05}, "alpha": 0.05, "planned_looks": 1}


def rows_from_effects(effects: dict, tasks) -> list:
    """Turn a table of paired effects into rows with binary outcomes a and b."""
    return [{"block": u, "item": t, "slice": t, "a": int(d < 0), "b": int(d > 0)}
            for u, ds in effects.items() for t, d in zip(tasks, ds)]


def load(name: str) -> list:
    doc = json.loads((HERE / f"{name}.json").read_text())
    return rows_from_effects(doc["effects"], doc["tasks"])


def clustered(seed, blocks: int, rows: int = 4, delta: float = 0.25, sd: float = 0.5657,
              rho: float = 0.5):
    """(effects, block_ids): Gaussian paired row effects with mean `delta`, variance
    sd**2 and within-block correlation rho. The true block-mean effect is `delta`."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, sd * np.sqrt(rho), blocks)
    noise = rng.normal(0, sd * np.sqrt(1 - rho), (blocks, rows))
    return (delta + shared[:, None] + noise).ravel(), np.repeat(np.arange(blocks), rows)


def release_rows(seed: int, users: int = 24, harm: float = 0.0, gain: float = 0.25) -> list:
    """Binary outcomes for tasks T1-T4; each user ran a random subset of at least two,
    some twice (stochastic repeats). B gains on T1-T3 and loses `harm` on T4."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        base = rng.uniform(0.35, 0.75)
        lift = rng.uniform(-0.1, 0.1)
        for t in rng.choice(4, size=int(rng.integers(2, 5)), replace=False):
            p_b = np.clip(base + lift + (gain if t < 3 else -harm), 0, 1)
            for _ in range(1 + int(rng.random() < 0.25)):
                rows.append({"block": f"U{u}", "item": f"T{t + 1}", "slice": f"T{t + 1}",
                             "a": int(rng.random() < base), "b": int(rng.random() < p_b)})
    return rows
