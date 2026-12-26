"""Rollout correction: importance weights, ESS, and binned mismatch (Lesson 27.6). You write this file.

old_logp      log-probs of the sampled tokens, recomputed by the trainer, [B, T]
rollout_logp  log-probs of the same tokens as the sampler recorded them, [B, T]
mask          1 on response tokens, 0 on padding
"""
from __future__ import annotations

import numpy as np


def token_is(old_logp, rollout_logp, mask, cap: float | None = None) -> np.ndarray:
    """One weight per token, [B, T]; 0 on padding. The log-ratio is clamped to [-20, 20].
    With a cap, weights above it are cut down to it (TIS)."""
    raise NotImplementedError("HINT: which policy belongs in the numerator if you sample from one and train another?")


def sequence_is(old_logp, rollout_logp, mask, cap: float | None = None) -> np.ndarray:
    """One weight per response, [B], from the product of its token ratios. No clamp here."""
    raise NotImplementedError("HINT: add logs, then exponentiate once.")


def ess(weights) -> float:
    """Kish effective sample size of a list of weights."""
    raise NotImplementedError("HINT: equal weights must give the number of weights.")


def mismatch(old_logp, rollout_logp, mask) -> dict:
    """{"k1", "k3", "mean_abs"} averaged over response tokens.

    k1 and k3 estimate KL(rollout || old) in nats, since the tokens were sampled by the
    rollout policy. mean_abs is the mean absolute log-ratio.
    """
    raise NotImplementedError("HINT: Lesson 27.4 has k1 and k3 for another pair of policies. Swap the roles.")


def mismatch_by_bin(old_logp, rollout_logp, mask, edges) -> list[dict]:
    """One dict per bin of the TRAINER probability: low, high, n, k1, k3, mean_abs.

    A bin holds low <= p < high; the last bin also holds p == high. An empty bin has n = 0
    and None for the three estimates.
    """
    raise NotImplementedError("HINT: bin by exp(old_logp), then reuse mismatch().")


def first_minibatch_clip(old_logp, rollout_logp, mask, eps: float, bypass: bool) -> float:
    """Share of response tokens whose PPO ratio lies outside [1 - eps, 1 + eps] on the first
    minibatch, before any update. The current policy is then the trainer's policy.

    bypass=False  decoupled mode: the denominator is old_logp
    bypass=True   the denominator is rollout_logp
    """
    raise NotImplementedError("HINT: write numerator and denominator for both modes before you code.")
