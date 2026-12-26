"""KL estimates and KL in the reward (Lesson 27.4). Reference."""
from __future__ import annotations

import numpy as np

from estimators import group_adv


def kl_k1(logp, ref_logp) -> np.ndarray:
    return np.asarray(logp, float) - np.asarray(ref_logp, float)


def kl_k3(logp, ref_logp) -> np.ndarray:
    log_u = np.asarray(ref_logp, float) - np.asarray(logp, float)
    return np.expm1(log_u) - log_u


def advantages(rewards, index, kl_tokens, mask, beta: float) -> np.ndarray:
    scores = np.asarray(rewards, float) - beta * (np.asarray(kl_tokens, float) * np.asarray(mask, float)).sum(axis=1)
    return group_adv(scores, index)
