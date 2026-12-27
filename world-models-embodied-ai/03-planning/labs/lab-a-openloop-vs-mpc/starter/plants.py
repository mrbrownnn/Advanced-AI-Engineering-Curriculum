"""Provided: two small plants and the tasks the planner sees. Read this file, do not edit it.

States are arrays with the state dimension LAST, so `f` works on one state (d,) and on a
batch (N, d). Actions are scalars: shape () or (N,).

A Task is what the PLANNER believes. The real plant is a separate function, and the
planner must never call it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Task:
    model: Callable        # (states, actions) -> predicted next states
    stage_cost: Callable   # (states, actions) -> cost per step
    terminal_cost: Callable  # (states,) -> cost of the last state
    a_max: float           # actions are clipped to [-a_max, a_max]


# ---- cart: position only, one step moves it by the action (Lesson WM3.1) ----

GOAL = 1.0


def cart_step(s, a):
    """The real cart: s' = s + a."""
    return np.asarray(s, float) + np.asarray(a, float)[..., None]


def cart_task(bias: float = 0.0, objective: str = "arrive") -> Task:
    """The planner's cart. Its model adds `bias` to every predicted step.

    objective="arrive": be at the goal at the END of the horizon with little effort. The
        best plan uses equal actions, as in the worked example.
    objective="track":  be close to the goal at EVERY step.
    """
    def model(s, a):
        return cart_step(s, a) + bias

    def miss(s):
        return (s[..., 0] - GOAL) ** 2

    if objective == "arrive":
        return Task(model, lambda s, a: a ** 2, lambda s: 5.0 * miss(s), 1.0)
    if objective == "track":
        return Task(model, lambda s, a: miss(s) + 0.05 * a ** 2, miss, 1.0)
    raise ValueError(objective)


# ---- pendulum: (angle, angular velocity), angle 0 is upright, too weak to lift directly ----

DT, GRAVITY, TORQUE = 0.05, 10.0, 4.0
HANGING = np.array([np.pi, 0.0])


def pendulum_step(s, a):
    """The real pendulum. `a` in [-1, 1] is a fraction of TORQUE, which is below GRAVITY."""
    s, a = np.asarray(s, float), np.asarray(a, float)
    speed = s[..., 1] + DT * (GRAVITY * np.sin(s[..., 0]) + TORQUE * np.clip(a, -1, 1))
    return np.stack([s[..., 0] + DT * speed, speed], axis=-1)


def pendulum_cost(s, a):
    """0 when upright and still. The real return of an episode is minus the sum of this."""
    return 1 - np.cos(s[..., 0]) + 0.02 * s[..., 1] ** 2 + 0.001 * a ** 2


def pendulum_task(bias: float = 0.0, terminal: bool = False) -> Task:
    """The planner's pendulum. Its model adds `bias` to the predicted angular velocity.

    terminal=True adds a hand-written value guess: how far the energy is from the energy
    of the upright rest position. It stands in for a learned terminal value.
    """
    def model(s, a):
        return pendulum_step(s, a) + np.array([0.0, bias])

    def energy_gap(s):
        return 0.5 * np.abs(0.5 * s[..., 1] ** 2 - GRAVITY * (1 - np.cos(s[..., 0])))

    return Task(model, pendulum_cost, energy_gap if terminal else lambda s: np.zeros(s.shape[:-1]), 1.0)
