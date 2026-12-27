"""Provided. Three small synthetic robot datasets. No real robot data is used.

One action row holds 7 values, in this order:
    dx, dy, dz            metres per step, robot BASE frame
    droll, dpitch, dyaw   radians per step, BASE frame
    gripper               absolute command, 0 = open, 1 = closed (not a delta)

What we assumed, and you may change: hand motion is a chain of smooth reaches with pauses,
reach speeds are log-normal, and about 1 step in 500 holds a teleoperation jump.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIMS = ("dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper")


@dataclass
class Episode:
    actions: np.ndarray      # (T, 7)
    start_rotation: np.ndarray   # (3, 3): hand axes in the base frame at step 0


@dataclass
class Dataset:
    name: str
    hz: int                  # recording rate
    train: list[Episode]
    held_out: list[Episode]


# name: (recording rate in Hz, typical hand speed in m/s, typical turn speed in rad/s, seed)
RECIPES = {
    "arm_a": (10, 0.10, 0.30, 1),
    "arm_a_second_site": (10, 0.09, 0.33, 2),    # same arm and rate, other operators
    "arm_b": (5, 0.12, 0.30, 3),                 # other arm, slower recording
}


def _episode(rng, hz, speed, turn, jump_size) -> Episode:
    steps = []
    for _ in range(4):
        seconds = rng.uniform(1.5, 3.0)
        n = int(seconds * hz)
        bell = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
        direction = np.append(rng.normal(size=3) * (1.0, 1.0, 0.6), rng.normal(size=3) * (0.3, 0.3, 1.0))
        size = np.repeat([speed, turn], 3) * rng.lognormal(0, 0.5) / hz
        reach = bell[:, None] * direction * size
        reach += rng.normal(size=reach.shape) * size * 0.03
        steps += [reach, rng.normal(size=(int(rng.uniform(0.3, 1.0) * hz), 6)) * size * 0.03]
    motion = np.concatenate(steps)
    jumps = rng.random(motion.shape) < 1 / 500
    motion[jumps] += (rng.choice([-1, 1], motion.shape) * rng.uniform(4, 12, motion.shape)
                      * jump_size * np.repeat([speed, turn], 3) / hz)[jumps]
    closed = np.zeros(len(motion))
    closed[int(len(motion) * rng.uniform(0.3, 0.5)):int(len(motion) * rng.uniform(0.7, 0.95))] = 1.0
    yaw = rng.uniform(-np.pi / 2, np.pi / 2)
    down = np.diag([1.0, -1.0, -1.0])            # the hand points at the table
    spin = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return Episode(np.column_stack([motion, closed]), spin @ down)


def load(name: str, train: int = 60, held_out: int = 30, jump_size: float = 1.0) -> Dataset:
    """The same arguments always give the same data. jump_size scales the teleoperation jumps only."""
    hz, speed, turn, seed = RECIPES[name]
    rng = np.random.default_rng(seed)
    episodes = [_episode(rng, hz, speed, turn, jump_size) for _ in range(train + held_out)]
    return Dataset(name, hz, episodes[:train], episodes[train:])


def stack(episodes: list[Episode]) -> np.ndarray:
    """All action rows of all episodes, shape (steps, 7)."""
    return np.concatenate([e.actions for e in episodes])
