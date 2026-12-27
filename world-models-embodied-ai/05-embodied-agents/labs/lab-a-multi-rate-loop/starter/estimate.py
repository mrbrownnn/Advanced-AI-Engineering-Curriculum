"""A scalar Kalman filter used as the fast target tracker (Lesson WM5.2). You write the TODOs."""
from __future__ import annotations


def kalman_update(x_prior: float, var_prior: float, z: float, var_z: float) -> tuple[float, float]:
    """Return (posterior mean, posterior variance)."""
    raise NotImplementedError("HINT: compute the gain first. Which input should win when var_z is small?")


class Tracker:
    """Position filter for a target whose motion is unknown (random-walk model).

    x      current estimate, metres
    var    its variance, m^2
    q      variance added per second without a measurement, m^2/s
    r      variance of one measurement, m^2
    t_obs  capture time of the newest measurement used
    """

    def __init__(self, x: float, var: float, q: float, r: float, t_obs: float):
        self.x, self.var, self.q, self.r, self.t_obs = x, var, q, r, t_obs

    def step(self, z: float, t_obs: float) -> None:
        """Predict to t_obs, then fuse z. Measurements arrive in order; some may be missing."""
        raise NotImplementedError("HINT: a missing frame means a longer wait. What happens to var meanwhile?")
