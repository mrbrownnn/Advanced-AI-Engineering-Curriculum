"""A stochastic sampler for a service: tables at start-up, any step count per request.

Each step draws from the Gaussian posterior q(x_next | x_t, x0) with x0 replaced by the
network's estimate:
    mean = c_x0 * x0_hat + c_x * x_t        variance = posterior variance
Works for "epsilon", "sample" and "v_prediction" networks.
"""
from __future__ import annotations

import numpy as np

from targets import to_x0_eps


class AncestralSampler:
    def __init__(self, betas, kind: str):
        self.kind = kind
        self.abar = np.cumprod(1 - np.asarray(betas))
        before = np.append(1.0, self.abar[:-1])
        self.posterior_variance = np.asarray(betas) * (1 - before) / (1 - self.abar)
        self.steps_run = 0

    def step(self, predict, x, t: int, t_next: int | None, rng):
        """One move from index t to index t_next; None means the clean end of the chain."""
        abar_t = self.abar[t]
        abar_next = 1.0 if t_next is None else self.abar[t_next]
        alpha = abar_t / abar_next                     # signal kept over this whole move
        x0_hat, _ = to_x0_eps(self.kind, predict(x, t), x, abar_t)
        mean = (abar_next ** 0.5 * (1 - alpha) * x0_hat + alpha ** 0.5 * (1 - abar_next) * x) / (1 - abar_t)
        self.steps_run += 1
        if t_next is None:
            return mean
        return mean + self.posterior_variance[t] ** 0.5 * rng.standard_normal(x.shape)

    def run(self, predict, x_start, steps, rng):
        x = np.array(x_start)
        for i, t in enumerate(steps):
            x = self.step(predict, x, t, steps[i + 1] if i + 1 < len(steps) else None, rng)
        return x
