"""Reference: timestep spacing and the DDIM family (Lesson GM2.3)."""
from __future__ import annotations

import numpy as np

from targets import to_x0_eps


def timesteps(T: int, n: int, spacing: str) -> list[int]:
    if not 1 <= n <= T:
        raise ValueError("need 1 <= n <= T")
    if spacing == "leading":
        return [i * (T // n) for i in range(n)][::-1]
    if spacing == "trailing":
        return [round(T - i * T / n) - 1 for i in range(n)]
    if spacing == "linspace":
        return [int(t) for t in np.linspace(T - 1, 0, n).round()]
    raise ValueError(spacing)


def ddim_sigma(abar_t: float, abar_next: float, eta: float) -> float:
    return eta * ((1 - abar_next) / (1 - abar_t)) ** 0.5 * (1 - abar_t / abar_next) ** 0.5


def ddim_step(x0_hat, eps_hat, abar_t: float, abar_next: float, eta: float, z):
    sigma = ddim_sigma(abar_t, abar_next, eta)
    return abar_next ** 0.5 * x0_hat + max(0.0, 1 - abar_next - sigma ** 2) ** 0.5 * eps_hat + sigma * z


def sample(predict, kind: str, abar, steps, eta: float, x_start, rng):
    x, nfe = np.array(x_start), 0
    for i, t in enumerate(steps):
        x0_hat, eps_hat = to_x0_eps(kind, predict(x, t), x, abar[t])
        nfe += 1
        abar_next = abar[steps[i + 1]] if i + 1 < len(steps) else 1.0
        z = rng.standard_normal(x.shape) if eta > 0 else 0.0
        x = ddim_step(x0_hat, eps_hat, abar[t], abar_next, eta, z)
    return x, nfe
