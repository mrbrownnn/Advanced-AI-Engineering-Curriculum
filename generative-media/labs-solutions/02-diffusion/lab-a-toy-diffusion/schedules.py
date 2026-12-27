"""Reference: noise schedules and closed-form noising (Lesson GM2.1)."""
from __future__ import annotations

import numpy as np


def linear_betas(T: int = 1000, first: float = 1e-4, last: float = 0.02) -> np.ndarray:
    return np.linspace(first, last, T)


def cosine_betas(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> np.ndarray:
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    return np.minimum(1 - f[1:] / f[:-1], max_beta)


def alpha_bar(betas) -> np.ndarray:
    return np.cumprod(1 - np.asarray(betas))


def snr(abar):
    return abar / (1 - abar)


def add_noise(x0, eps, abar):
    return abar ** 0.5 * x0 + (1 - abar) ** 0.5 * eps
