"""KL estimates and KL in the reward (Lesson 27.4). You write this file.

Uses group_adv from your Lab A (sample std, eps 1e-6). All arrays are NumPy, [B, T] unless noted.
"""
from __future__ import annotations

import numpy as np


def kl_k1(logp, ref_logp) -> np.ndarray:
    """Per-token k1 estimate of KL(policy || reference), in nats. May be negative."""
    raise NotImplementedError("HINT: Lesson 27.4 defines k1. Which policy is in the numerator?")


def kl_k3(logp, ref_logp) -> np.ndarray:
    """Per-token k3 estimate, in nats. Never negative."""
    raise NotImplementedError("HINT: u is reference over policy.")


def advantages(rewards, index, kl_tokens, mask, beta: float) -> np.ndarray:
    """One advantage per response, [B], with KL in the reward.

    rewards [B], index [B] prompt ids, kl_tokens [B, T] per-token KL, mask [B, T].
    The penalty is the KL summed over the response's own tokens. With beta = 0 this is the
    plain group advantage.
    """
    raise NotImplementedError("HINT: penalize first, then center and scale. Padding costs nothing.")
