"""A scalar Kalman filter used as the fast target tracker (Lesson WM5.2)."""
from __future__ import annotations


def kalman_update(x_prior: float, var_prior: float, z: float, var_z: float) -> tuple[float, float]:
    k = var_prior / (var_prior + var_z)
    return x_prior + k * (z - x_prior), (1 - k) * var_prior


class Tracker:
    def __init__(self, x: float, var: float, q: float, r: float, t_obs: float):
        self.x, self.var, self.q, self.r, self.t_obs = x, var, q, r, t_obs

    def step(self, z: float, t_obs: float) -> None:
        prior = self.var + self.q * (t_obs - self.t_obs)
        self.x, self.var = kalman_update(self.x, prior, z, self.r)
        self.t_obs = t_obs
