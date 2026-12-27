"""Provided plumbing: the target, the camera and planner, and the fast joint loop. Read it.

One axis, metres and seconds. Everything runs on one simulated clock.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    t_obs: float          # capture time of the observation this chunk is based on
    actions: tuple        # position setpoints in metres, one per action period


@dataclass(frozen=True)
class Command:
    status: str           # "none", "run", "hold" or "stop"
    setpoint: float | None   # metres; None means "brake to standstill"
    age_s: float          # command age at the moment the actuator applies it; inf for "none"
    chunk_id: int | None


@dataclass(frozen=True)
class Config:
    speed: float = 0.2            # m/s; the peak speed when motion is "weave"
    motion: str = "conveyor"      # "conveyor": constant speed. "weave": sine, 0.1 m amplitude
    sense_ms: int = 50
    infer_ms: int = 300
    jitter: float = 0.0           # sigma of a lognormal factor on infer_ms
    spike_prob: float = 0.0       # share of inferences that take spike_factor times longer
    spike_factor: float = 1.0
    drop_prob: float = 0.0        # share of captures where the camera returns its previous frame
    chunk_len: int = 25
    action_hz: int = 50
    control_hz: int = 500
    act_ms: int = 20              # delay between the action tick and the actuator applying it
    lead_ms: int = 350            # start the next inference when this much of the chunk is left
    policy: str = "static"        # "static": go to where the target was. "extrapolate": predict it
    tracker: bool = False         # take the target position from the fast tracker instead
    max_age_s: float = math.inf   # watchdog limit
    duration_s: float = 20.0
    seed: int = 0


class Target:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def __call__(self, t: float) -> float:
        if self.cfg.motion == "conveyor":
            return self.cfg.speed * t
        return 0.1 * math.sin(self.cfg.speed / 0.1 * t)


class Planner:
    """A slow policy. It looks once, thinks for infer_ms, and returns a chunk of setpoints."""

    NOISE = 0.002          # metres, standard deviation of one detection

    def __init__(self, cfg: Config, target: Target):
        self.cfg, self.target = cfg, target
        self.rng = np.random.default_rng(cfg.seed)
        self.last_t_obs = 0.0
        self.count = 0

    def _see(self, t: float) -> float:
        return self.target(t) + self.rng.normal(0, self.NOISE)

    def request(self, ms: int) -> tuple[int, Chunk]:
        """Capture now. Returns (time in ms when the chunk is ready, the chunk)."""
        c = self.cfg
        dropped = self.rng.random() < c.drop_prob
        t_obs = self.last_t_obs if dropped else ms / 1000
        self.last_t_obs = t_obs
        here = self._see(t_obs)
        velocity = (here - self._see(t_obs - 0.1)) / 0.1 if c.policy == "extrapolate" else 0.0
        nominal = (c.sense_ms + c.infer_ms + c.act_ms) / 1000
        actions = tuple(here + velocity * (nominal + i / c.action_hz) for i in range(c.chunk_len))
        infer = c.infer_ms * math.exp(self.rng.normal(0, c.jitter)) if c.jitter else c.infer_ms
        if self.rng.random() < c.spike_prob:
            infer *= c.spike_factor
        chunk = Chunk(self.count, t_obs, actions)
        self.count += 1
        return ms + c.sense_ms + round(infer), chunk


class Joint:
    """Point mass under a critically damped position loop with an acceleration limit."""

    OMEGA, A_MAX = 30.0, 5.0

    def __init__(self):
        self.x = self.v = 0.0

    def step(self, setpoint: float | None, dt: float) -> None:
        if setpoint is None:
            a = -self.v / dt
        else:
            a = self.OMEGA ** 2 * (setpoint - self.x) - 2 * self.OMEGA * self.v
        a = max(-self.A_MAX, min(self.A_MAX, a))
        self.x += self.v * dt + 0.5 * a * dt * dt
        self.v += a * dt
