"""Advantages, clipped loss, and token weights (Lessons 27.1-27.2). You write this file.

Shapes: B responses, T token positions, padded on the right. `mask` is 1 on response
tokens and 0 on padding. Use NumPy; do not modify the inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClipResult:
    """One entry per token.

    loss   minimized per-token loss, before aggregation
    grad   derivative of loss with respect to the token's current log-probability
    upper  bool, the upper clip decides the loss (advantage positive)
    lower  bool, the lower clip decides the loss (advantage negative)
    dual   bool, the dual clip decides the loss (advantage negative)
    """
    loss: np.ndarray
    grad: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    dual: np.ndarray


def gae(rewards, values, mask, gamma: float, lam: float) -> np.ndarray:
    """GAE advantages [B, T], NOT whitened. Zero on masked positions.

    The value after the last response token is 0. A masked position is skipped: it
    neither contributes a TD residual nor breaks the recursion around it.
    """
    raise NotImplementedError("HINT: go backwards in time and carry two numbers.")


def whiten(adv, mask) -> np.ndarray:
    """Shift and scale so that masked-in entries have mean 0 and SAMPLE std 1; 0 elsewhere."""
    raise NotImplementedError("HINT: padding must not enter the mean or the std.")


def group_adv(scores, index, eps: float = 1e-6, std_kind: str = "sample") -> np.ndarray:
    """One advantage per response, [B].

    scores    one scalar reward per response
    index     prompt id per response; equal ids form a group, in any order
    std_kind  "sample" (divide by N-1), "population" (divide by N), or "none"
              (score - mean, the Dr. GRPO setting)
    A group with one response uses mean 0 and std 1, as in the pinned function.
    """
    raise NotImplementedError("HINT: Lesson 27.1, 'Implementation detail matters'.")


def loo_adv(scores, index) -> np.ndarray:
    """Score minus the mean of the OTHER responses in the group. Baseline 0 if there are none."""
    raise NotImplementedError("HINT: a response must not appear in its own baseline.")


def clipped_loss(logp, old_logp, adv, eps_l: float, eps_h: float, dual: float | None = 3.0) -> ClipResult:
    """Decoupled clip with optional dual clip. Inputs broadcast; `dual=None` turns it off.

    The log-ratio is clamped to [-20, 20] before exp. On a boundary (r exactly 1 + eps_h,
    say) the token does not count as clipped.
    """
    raise NotImplementedError("HINT: list the regions by sign of adv and size of r. Where is the loss flat?")


def token_weights(mask, mode: str, horizon: float | None = None) -> np.ndarray:
    """Weights w [B, T] such that the scalar loss is (w * token_loss).sum().

    Modes: "token-mean", "token-sum", "seq-mean-token-sum",
    "seq-mean-token-sum-norm" (needs `horizon`, a constant), "seq-mean-token-mean".
    The sequence mean runs over responses that have at least one token. A response with
    no tokens gets weight 0, never NaN. An unknown mode raises ValueError.
    """
    raise NotImplementedError("HINT: Lesson 27.2 gives the weight of one token for two of the modes.")
