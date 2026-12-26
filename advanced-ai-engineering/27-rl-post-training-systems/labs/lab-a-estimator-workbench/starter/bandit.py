"""Entropy of a tabular softmax policy under policy gradient (Lesson 27.2). You write this file.

One state, K actions, logits [K]. `adv` holds one advantage per action and has mean 0
under the policy. Entropy is in nats.
"""
from __future__ import annotations

import numpy as np


def entropy(logits) -> float:
    """Entropy of softmax(logits). Must stay finite when a probability underflows to 0."""
    raise NotImplementedError("HINT: what is p log p as p goes to 0?")


def exact_step(logits, adv, eta: float) -> np.ndarray:
    """New logits after one step of the expected policy gradient. No sampling."""
    raise NotImplementedError("HINT: Lesson 27.2 gives the logit change of action a.")


def predicted_dH(logits, adv, eta: float) -> float:
    """First-order prediction of the entropy change for exact_step."""
    raise NotImplementedError("HINT: a covariance under the policy, not under a uniform average.")


def crossing_step(entropies, threshold: float) -> int | None:
    """Index of the first entry strictly below the threshold, or None if there is none."""
    raise NotImplementedError("HINT: a run that never crosses is censored. Do not report its last step.")
