"""LM fusion for transducers (Lesson 5.6)."""
from __future__ import annotations

import numpy as np


def fused(log_e2e, log_ext, log_ilm, lam: float, mu: float):
    return log_e2e + lam * log_ext - mu * log_ilm


def tie_mu(x, y, lam: float) -> float:
    if x[2] == y[2]:
        raise ValueError("equal internal scores: mu cannot change the order")
    return (fused(*x, lam, 0.0) - fused(*y, lam, 0.0)) / (x[2] - y[2])


def internal_lm(logits_without_acoustics, vocab: int):
    z = np.asarray(logits_without_acoustics, dtype=float)[:vocab]
    return z - np.logaddexp.reduce(z)


def term_recall(pairs, terms) -> float:
    def count(y, term):
        n = len(term)
        return sum(tuple(y[i:i + n]) == tuple(term) for i in range(len(y) - n + 1))
    want = sum(count(r, t) for r, _ in pairs for t in terms)
    hit = sum(min(count(r, t), count(h, t)) for r, h in pairs for t in terms)
    return hit / want if want else float("nan")
