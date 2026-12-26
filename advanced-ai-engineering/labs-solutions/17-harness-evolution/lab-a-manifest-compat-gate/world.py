"""Provided plumbing: a synthetic replay server. Not part of the exercise.

`replay(manifest, items, ...)` returns one pass/fail per item. The effects are
synthetic and chosen by you, so you know the right answer and can check whether
your attribution finds it. The server also has state that no manifest records.
"""
from __future__ import annotations

import numpy as np

BASELINE = {
    "model": "synth-a-20250101", "region": "local", "params": {"temperature": 1.0},
    "system_prompt": "prompt-A", "demos": "demos-1", "schema": "order_v3",
    "parser": "parser-1", "retry_policy": "retry-1", "routing": "route-1",
}


class World:
    """effects: {field: drop} applies when that field differs from BASELINE.
    interactions: {(field, field): extra drop} applies when both differ.
    drift: extra drop applied by the provider and recorded nowhere.
    noise: probability that one replay of one item flips its outcome.
    """

    def __init__(self, effects=None, interactions=None, drift=0.0, noise=0.0,
                 base=0.96, seed=17):
        self.effects = dict(effects or {})
        self.interactions = dict(interactions or {})
        self.drift, self.noise, self.base, self.seed = drift, noise, base, seed
        self._calls = 0

    def true_pass_rate(self, manifest: dict) -> float:
        changed = {k for k in BASELINE if manifest.get(k) != BASELINE[k]}
        p = self.base - self.drift - sum(v for k, v in self.effects.items() if k in changed)
        p -= sum(v for pair, v in self.interactions.items() if set(pair) <= changed)
        return min(1.0, max(0.0, p))

    def replay(self, manifest: dict, items: int) -> list[int]:
        """Same frozen items every call, in the same order (common random numbers)."""
        u = np.random.default_rng(self.seed).permutation(items)
        passed = (u < round(self.true_pass_rate(manifest) * items)).astype(int)
        self._calls += 1
        if self.noise:
            flips = np.random.default_rng([self.seed, self._calls]).random(items) < self.noise
            passed = passed ^ flips
        return passed.tolist()
