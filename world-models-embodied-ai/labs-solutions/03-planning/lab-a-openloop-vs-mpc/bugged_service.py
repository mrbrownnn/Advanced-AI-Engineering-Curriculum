"""A long-running cart controller that learns its model error online.

It uses the closed-form plan of Lesson WM3.1 (equal actions over the horizon) instead of
CEM, so it needs no sampling. The estimate is smoothed because the real sensor is noisy.
"""
from __future__ import annotations


class CartService:
    def __init__(self, goal: float, horizon: int, model_bias: float, gain: float = 0.2):
        self.goal, self.horizon, self.model_bias = goal, horizon, model_bias
        self.gain = gain            # smoothing gain in (0, 1]
        self.estimate = 0.0         # estimated error of the model, per step
        self.predicted = None       # what the last decision expected to observe next
        self.log = []

    def predict(self, s: float, a: float) -> float:
        """Next position according to the corrected model."""
        return s + a + self.model_bias + self.estimate

    def act(self, observed: float) -> float:
        """Read one observation, update the estimate, and return the next action."""
        residual = 0.0
        if self.predicted is not None:
            residual = observed - self.predicted
            self.estimate += self.gain * residual  # residual is what the estimate still misses
        action = (self.goal - observed) / self.horizon - self.model_bias - self.estimate
        self.predicted = self.predict(observed, action)
        self.log.append({"observed": observed, "action": action, "residual": residual,
                         "estimate": self.estimate})
        return action
