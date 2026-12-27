"""Reference: path, target, conversions and loss (Lessons GM5.2 and GM5.3)."""
from __future__ import annotations


def _column(t, x):
    """Give a [batch] tensor of times a trailing axis so that it broadcasts over x."""
    return t.reshape(-1, 1) if getattr(t, "ndim", 0) == 1 else t


def interpolate(x0, x1, t):
    t = _column(t, x0)
    return (1 - t) * x0 + t * x1


def target_velocity(x0, x1):
    return x1 - x0


def to_data(x_t, v, t):
    return x_t + (1 - _column(t, x_t)) * v


def to_noise(x_t, v, t):
    return x_t - _column(t, x_t) * v


def cfm_loss(model, x0, x1, t):
    error = model(interpolate(x0, x1, t), t) - target_velocity(x0, x1)
    return (error ** 2).sum(dim=1).mean()
