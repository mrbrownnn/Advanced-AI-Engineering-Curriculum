"""Provided. A 2-D Gaussian mixture whose best possible denoiser is known in closed form.

Array index i = 0..T-1 is the README's step t = i + 1. Every file in this lab uses the
0-based index and calls it t.

A `predict` function has the signature predict(x, t) -> array like x, where x is a numpy
array [N, 2] and t is one integer index. The exact denoiser and a trained network share it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mixture:
    centers: np.ndarray      # [K, 2]
    weights: np.ndarray      # [K], sums to 1
    sigma: float             # standard deviation of every component, per axis

    def sample(self, n: int, rng) -> np.ndarray:
        k = rng.choice(len(self.weights), size=n, p=self.weights)
        return self.centers[k] + self.sigma * rng.standard_normal((n, 2))

    def scaled(self, scale: float, shift: float) -> "Mixture":
        return Mixture(self.centers * scale + shift, self.weights, self.sigma * scale)

    def near_mode(self, x) -> float:
        """Fraction of points within 3 sigma of some center."""
        d = np.linalg.norm(x[:, None] - self.centers[None], axis=2).min(axis=1)
        return float((d < 3 * self.sigma).mean())

    def best(self, x, abar: float):
        """(E[x0 | x_t = x], E[eps | x_t = x]): no network can have a lower loss than these."""
        a, var = abar ** 0.5, abar * self.sigma ** 2 + 1 - abar
        mean = a * self.centers                                        # of each component at this step
        logw = np.log(self.weights) + (x @ mean.T - (mean ** 2).sum(axis=1) / 2) / var
        w = np.exp(logw - logw.max(axis=1, keepdims=True))             # which component made x?
        center = (w / w.sum(axis=1, keepdims=True)) @ self.centers
        rest = (x - a * center) / var
        return center + a * self.sigma ** 2 * rest, (1 - abar) ** 0.5 * rest


DATA = Mixture(np.array([[-0.8, -0.6], [-0.2, 0.8], [0.5, 0.1], [0.9, 0.8], [0.3, -0.8]]),
               np.array([0.10, 0.15, 0.20, 0.35, 0.20]), 0.07)


def exact_predictor(mix: Mixture, abar, kind: str = "epsilon"):
    """A perfect model trained with cumulative signal `abar` and output type `kind`."""
    def predict(x, t):
        x0, eps = mix.best(x, abar[t])
        return {"epsilon": eps, "sample": x0,
                "v_prediction": abar[t] ** 0.5 * eps - (1 - abar[t]) ** 0.5 * x0}[kind]
    return predict


def text_scatter(x, width: int = 41, height: int = 17, limit: float = 1.5) -> str:
    """A scatter plot in characters. Darker character = more points. '<' counts points outside."""
    h, _, _ = np.histogram2d(x[:, 1], x[:, 0], bins=(height, width), range=[[-limit, limit]] * 2)
    shades = " .:+*#@"
    level = np.minimum(np.ceil(np.log2(h + 1)).astype(int), len(shades) - 1)
    rows = ["|" + "".join(shades[v] for v in row) + "|" for row in level[::-1]]
    return "\n".join(rows) + f"\n outside the frame: {1 - h.sum() / len(x):.0%}"
