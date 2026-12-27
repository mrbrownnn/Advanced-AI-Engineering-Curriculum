"""Provided. The full reverse chain, one step per training step, written with the score.

    x[t-1] = (x[t] + beta[t] * score) / sqrt(1 - beta[t]) + sqrt(posterior variance) * z

It uses your prediction converter and your score relation. It trusts the schedule and the
prediction type that you pass in; nothing here can know what the network was trained with.
"""
from __future__ import annotations

import numpy as np

from schedules import alpha_bar
from targets import score_from_eps, to_x0_eps


def reverse_chain(predict, betas, kind: str, n: int, rng, start: int | None = None) -> np.ndarray:
    """n samples. Starts from pure noise at index `start` (default: the last step, T-1)."""
    abar = alpha_bar(betas)
    x = rng.standard_normal((n, 2))
    for t in range(len(betas) - 1 if start is None else start, -1, -1):
        _, eps = to_x0_eps(kind, predict(x, t), x, abar[t])
        x = (x + betas[t] * score_from_eps(eps, abar[t])) / np.sqrt(1 - betas[t])
        if t > 0:
            variance = betas[t] * (1 - abar[t - 1]) / (1 - abar[t])
            x = x + np.sqrt(variance) * rng.standard_normal(x.shape)
    return x
