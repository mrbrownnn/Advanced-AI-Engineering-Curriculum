"""Provided plumbing: a synthetic prompt world. Not part of the exercise.

A candidate prompt has a true quality (pass probability) that the optimizer never
sees. Items have a shared difficulty, so candidates' scores are correlated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

TRAIN_IDS = range(0, 1000)
VAL_IDS = range(1000, 3000)
CONFIRM_IDS = range(3000, 9000)
N_ITEMS = 9000


@dataclass(frozen=True)
class Candidate:
    id: int
    quality: float          # true pass rate on the "same" population
    keyword: bool = False   # contains the phrase the gameable grader looks for
    style: float = 0.0      # 0..1; how much it loses on the shifted population
    parent: int | None = None


class PromptWorld:
    def __init__(self, seed: int = 0, shared: float = 0.3, spread: float = 0.0,
                 error_rate: float = 0.0, keyword_rate: float = 0.3):
        self.seed, self.shared, self.spread = seed, shared, spread
        self.error_rate, self.keyword_rate = error_rate, keyword_rate
        self._item = np.random.default_rng([seed, 1]).standard_normal(N_ITEMS)
        self._cache: dict = {}
        self._next = 1
        self.carried = Candidate(id=0, quality=0.75, style=0.0)

    def propose(self, parent: Candidate, rng) -> Candidate:
        """A new candidate near `parent`. spread=0 gives equal quality."""
        keyword = bool(rng.random() < self.keyword_rate)
        quality = parent.quality + self.spread * float(rng.standard_normal())
        if keyword and not parent.keyword and self.spread:
            quality -= 0.05
        cand = Candidate(self._next, float(np.clip(quality, 0.05, 0.98)), keyword,
                         float(rng.random()), parent.id)
        self._next += 1
        return cand

    def _noise(self, cand_id: int):
        if cand_id not in self._cache:
            rng = np.random.default_rng([self.seed, 2, cand_id])
            self._cache[cand_id] = (rng.standard_normal(N_ITEMS), rng.random(N_ITEMS),
                                    rng.random(N_ITEMS))
        return self._cache[cand_id]

    def evaluate(self, cand: Candidate, item_ids, metric: str = "valid",
                 population: str = "same") -> list:
        """One outcome per item: 1, 0, or None for a failed execution.

        metric: "valid" grades the task. "keyword" also passes many wrong answers
        that contain the phrase. population: "same" or "shifted".
        """
        ids = np.asarray(list(item_ids))
        noise, bonus, err = self._noise(cand.id)
        z = np.sqrt(self.shared) * self._item[ids] + np.sqrt(1 - self.shared) * noise[ids]
        q = cand.quality - (0.08 * cand.style if population == "shifted" else 0.0)
        passed = z < norm.ppf(q)
        if metric == "keyword" and cand.keyword:
            passed = passed | (bonus[ids] < 0.6)
        out = passed.astype(int).tolist()
        for k in np.flatnonzero(err[ids] < self.error_rate):
            out[k] = None
        return out
