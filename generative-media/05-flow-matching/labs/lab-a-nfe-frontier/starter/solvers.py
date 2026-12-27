"""Time grid and fixed-step ODE solvers (Lessons GM5.1 and GM5.3). You write this file.

A field is a function v(x, t) with t a float. x is a tensor or a plain float.
A grid is a list of n + 1 increasing times from 0 (noise) to 1 (data). Steps may differ in size.
Do not change x in place: the caller keeps using its noise sample.
"""
from __future__ import annotations


def time_grid(n: int, shift: float = 1.0) -> list[float]:
    """n + 1 values of t. shift = 1 gives equal steps.

    The shift formula of Lesson GM5.3 acts on the NOISE LEVEL, which runs from 1 to 0 as
    t runs from 0 to 1. shift > 1 must place more steps near the noise end.
    """
    raise NotImplementedError("HINT: on the linear path, what is the noise level at time t?")


def euler(v, x, grid) -> list:
    """All n + 1 states, starting with x. The sample is the last one. Costs n evaluations."""
    raise NotImplementedError("HINT: the step size comes from two neighbouring grid values.")


def heun(v, x, grid) -> list:
    """Same contract as euler, second order. Costs exactly 2n evaluations.

    Apply the correction on every step, also the last.
    """
    raise NotImplementedError("HINT: take an Euler step, look at the velocity there, and use both.")


def steps_for_nfe(solver: str, nfe: int) -> int:
    """Steps that spend exactly `nfe` evaluations with "euler" or "heun".

    Raise ValueError when no whole number of steps (at least 1) spends exactly that budget.
    """
    raise NotImplementedError("HINT: solvers are compared at equal evaluations, not at equal steps.")
