"""Provided. Simulated stage times, and a moving object to follow.

The mean times are the ILLUSTRATIVE numbers of Lesson WM4.4: 10 ms before the model, 50 ms
prefill for 276 tokens, 15 ms per action token, 8 ms per step of a 10-step head. They are not
measurements of any model. The rest is assumed too: prefill grows linearly with the prefix,
every stage has log-normal jitter, and token time can be scaled for a lower weight precision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_DIMS = 7
HEAD_STEPS = 10


@dataclass(frozen=True)
class StageTimes:
    pre_ms: float = 10.0
    prefill_ms: float = 50.0        # for 276 prefix tokens
    token_ms: float = 15.0
    head_step_ms: float = 8.0
    jitter: float = 0.08            # sigma of the log-normal factor on each stage
    slow_share: float = 0.0         # share of calls that meet another job on the device
    slow_factor: float = 2.0        # how much slower the model stages are in such a call

    def sample(self, scheme: str, chunk: int, prefix: int, calls: int, seed: int = 0) -> np.ndarray:
        """Total seconds of `calls` calls. scheme is "tokens" or "head"."""
        rng = np.random.default_rng(seed)
        jitter = rng.lognormal(0.0, self.jitter, (calls, 3))
        slow = np.where(rng.random(calls) < self.slow_share, self.slow_factor, 1.0)
        if scheme == "tokens":
            action = ACTION_DIMS * chunk * self.token_ms
        elif scheme == "head":
            action = HEAD_STEPS * self.head_step_ms
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
        parts = np.array([self.pre_ms, self.prefill_ms * prefix / 276, action])
        return (jitter * parts * np.column_stack([np.ones(calls), slow, slow])).sum(axis=1) / 1000


def object_position(t, speed: float):
    """Metres, along one axis. The object swings back and forth; `speed` is its top speed in m/s."""
    t = np.asarray(t, dtype=float)
    return 0.7 * speed * np.sin(t) + 0.3 * speed / 2.7 * np.sin(2.7 * t + 1.0)


def tracking_error(observed, executed, speed: float) -> float:
    """RMS distance in metres between the object and an idealized policy that follows it.

    `observed[i]` is the time of the camera frame behind action i. `executed[i]` is when the action
    starts, and it holds until the next one starts. The policy reads position and velocity exactly
    and extrapolates in a straight line to the moment it acts, so it even knows its own delay.
    """
    observed, executed = np.asarray(observed), np.asarray(executed)
    grid = np.arange(executed[0], executed[-1], 0.005)
    i = np.searchsorted(executed, grid, side="right") - 1
    velocity = (object_position(observed, speed) - object_position(observed - 1e-3, speed)) / 1e-3
    command = object_position(observed, speed) + velocity * (executed - observed)
    return float(np.sqrt(np.mean((command[i] - object_position(grid, speed)) ** 2)))
