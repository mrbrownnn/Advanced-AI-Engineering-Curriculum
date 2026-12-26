"""Entropy of a tabular softmax policy under policy gradient (Lesson 27.2). Reference."""
from __future__ import annotations

import numpy as np

from tiny_policy import softmax


def entropy(logits) -> float:
    pi = softmax(np.asarray(logits, float))
    return float(-(pi * np.log(np.maximum(pi, 1e-300))).sum())


def exact_step(logits, adv, eta: float) -> np.ndarray:
    logits = np.asarray(logits, float)
    return logits + eta * softmax(logits) * np.asarray(adv, float)


def predicted_dH(logits, adv, eta: float) -> float:
    pi = softmax(np.asarray(logits, float))
    logpi, x = np.log(pi), pi * np.asarray(adv, float)
    return float(-eta * ((pi * logpi * x).sum() - (pi * logpi).sum() * (pi * x).sum()))


def crossing_step(entropies, threshold: float) -> int | None:
    for step, h in enumerate(entropies):
        if h < threshold:
            return step
    return None
