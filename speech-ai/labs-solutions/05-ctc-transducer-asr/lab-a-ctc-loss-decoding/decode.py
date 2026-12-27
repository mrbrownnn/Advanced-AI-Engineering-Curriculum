"""Decoding with CTC posteriors and a word LM (Lesson 5.2)."""
from __future__ import annotations

import numpy as np

from ctc import collapse


def greedy(log_probs, blank: int = 0) -> list[int]:
    return collapse(np.argmax(log_probs, axis=1), blank)


def fused_score(log_ctc: float, log_lm: float, n_words: int, alpha: float, beta: float) -> float:
    return log_ctc + alpha * log_lm + beta * n_words


def tie_beta(a, b, alpha: float) -> float:
    if a[2] == b[2]:
        raise ValueError("equal word counts: the word bonus cannot change the order")
    return (fused_score(*a, alpha, 0.0) - fused_score(*b, alpha, 0.0)) / (b[2] - a[2])


def pick_weights(dev_grid: dict) -> tuple[float, float]:
    return min(dev_grid, key=lambda k: (dev_grid[k]["wer"], dev_grid[k]["ins"], k))
