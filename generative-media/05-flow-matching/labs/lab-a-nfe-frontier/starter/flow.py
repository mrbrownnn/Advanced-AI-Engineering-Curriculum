"""Path, target, conversions and loss (Lessons GM5.2 and GM5.3). You write this file.

Convention: t = 0 is noise (x0), t = 1 is data (x1), linear path.
x0, x1, x_t and v are tensors [batch, dim], or plain floats for hand checks.
t is a number, or a [batch] tensor with one time per row. Support both in every function
that takes t. Take care with a [batch] tensor: when batch equals dim, a wrong broadcast
raises no error.
"""
from __future__ import annotations


def interpolate(x0, x1, t):
    """The training point x_t on the straight line from x0 to x1."""
    raise NotImplementedError("HINT: which end must you get at t = 0?")


def target_velocity(x0, x1):
    """The conditional target: the time derivative of interpolate."""
    raise NotImplementedError("HINT: differentiate the straight line with respect to t.")


def to_data(x_t, v, t):
    """The data estimate implied by velocity v at (x_t, t)."""
    raise NotImplementedError("HINT: how much time is left until the data end?")


def to_noise(x_t, v, t):
    """The noise estimate implied by velocity v at (x_t, t)."""
    raise NotImplementedError("HINT: walk back to t = 0 at constant velocity.")


def cfm_loss(model, x0, x1, t):
    """Scalar loss: squared Euclidean norm of the error per row, then the mean over rows.

    model(x, t) returns [batch, dim]. t is a [batch] tensor. Call the model once.
    """
    raise NotImplementedError("HINT: at which point, and at which time, is the network asked for a velocity?")
