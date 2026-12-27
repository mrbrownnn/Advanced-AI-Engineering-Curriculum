"""Prediction targets, conversions and the score (Lessons GM2.2, GM2.4). You write this file.

`kind` uses the names of the diffusers configuration field prediction_type:
    "epsilon"        the network outputs the noise
    "sample"         the network outputs x0
    "v_prediction"   the network outputs v
Any other kind raises ValueError. abar is a number or broadcasts against the arrays.
Use + - * / ** only, so that numpy arrays, torch tensors and floats all work.
"""
from __future__ import annotations


def make_target(kind: str, x0, eps, abar):
    """What the network should output for this clean sample and this noise."""
    raise NotImplementedError("HINT: Lesson GM2.2 defines all three.")


def to_x0_eps(kind: str, pred, x_t, abar):
    """Return (x0_hat, eps_hat) implied by a network output `pred` at input x_t.

    Do not clip. Do not add a small constant to a denominator. "v_prediction" must work
    for every abar in [0, 1], ends included. "epsilon" needs abar > 0, "sample" abar < 1.
    """
    raise NotImplementedError("HINT: for v, solve the two equations x_t = a x0 + b eps and v = a eps - b x0.")


def score_from_eps(eps, abar):
    """The score of the noised data at x_t, from a noise prediction."""
    raise NotImplementedError("HINT: which way does the noise push a point, and which way does the score point?")
