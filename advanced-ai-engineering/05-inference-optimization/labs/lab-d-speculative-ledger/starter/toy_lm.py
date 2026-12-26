"""Provided. Toy target and draft language models, and an ASSUMED time model.

Tokens are 0..VOCAB-1 and the next-token distribution depends only on the last token.
Domains differ in how far the draft is from the target:
    q = (1 - mismatch) * p + mismatch * (an unrelated distribution)
"mixed" gives each prompt its own mismatch, so acceptance is not i.i.d. across prompts.
Times are assumptions, not measurements: any speed result is a result about them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VOCAB = 16
DOMAINS = {"easy": (0.1, 0.1), "hard": (0.9, 0.9), "mixed": (0.05, 0.95)}   # mismatch range


def tables(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(target, unrelated), each [VOCAB, VOCAB]; row = last token."""
    rng = np.random.default_rng(seed)
    return tuple(rng.dirichlet(np.full(VOCAB, 0.3), size=VOCAB) for _ in range(2))


def draft_table(target, unrelated, mismatch: float) -> np.ndarray:
    return (1 - mismatch) * target + mismatch * unrelated


@dataclass(frozen=True)
class Times:
    """A step costs base + per_token * (tokens processed in the whole batch), in ms.

    With batch 1 the base (moving weights) dominates. With a large batch the base is
    already shared, so the extra positions that verification adds cost real time.
    """
    target_base: float = 20.0
    target_per_token: float = 0.3
    draft_base: float = 2.0
    draft_per_token: float = 0.03
    bookkeeping: float = 1.0

    def target_step(self, batch: int) -> float:
        return self.target_base + self.target_per_token * batch

    def draft(self, gamma: int, batch: int) -> float:
        return gamma * (self.draft_base + self.draft_per_token * batch)

    def verify(self, gamma: int, batch: int) -> float:
        return self.target_base + self.target_per_token * batch * (gamma + 1)
