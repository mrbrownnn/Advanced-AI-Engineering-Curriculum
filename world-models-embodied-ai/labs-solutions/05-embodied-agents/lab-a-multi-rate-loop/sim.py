"""Provided plumbing: runs the three loops on one simulated millisecond clock. Read it.

"Threads" here are events on that clock, so every run is exactly repeatable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from estimate import Tracker
from stream import ActionStream
from world import Command, Config, Joint, Planner, Target

WARMUP_S = 2.0            # errors before this time are not logged
TRACKER_MS, TRACKER_DELAY_MS, TRACKER_NOISE = 10, 10, 0.005


@dataclass
class Log:
    chunks: list = field(default_factory=list)   # (chunk_id, t_obs, t_ready), one per inference
    applied: list = field(default_factory=list)  # (t_apply, Command), one per action tick
    errors: list = field(default_factory=list)   # robot minus target in metres, one per control tick


def run(cfg: Config, stream_cls=ActionStream) -> Log:
    if 1000 % cfg.action_hz or 1000 % cfg.control_hz:
        raise ValueError("rates must divide 1000 Hz")
    action_ms, control_ms = 1000 // cfg.action_hz, 1000 // cfg.control_hz
    target, joint, log = Target(cfg), Joint(), Log()
    planner = Planner(cfg, target)
    stream = stream_cls(cfg.action_hz, cfg.act_ms / 1000, cfg.max_age_s)
    tracker = Tracker(x=0.0, var=1.0, q=0.002, r=TRACKER_NOISE ** 2, t_obs=0.0)
    camera = np.random.default_rng(cfg.seed + 10_000)
    pending, in_flight, setpoint = None, [], 0.0
    for ms in range(int(cfg.duration_s * 1000)):
        now = ms / 1000
        if pending and ms >= pending[0]:
            stream.install(pending[1], now)
            pending = None
        if cfg.tracker and ms % TRACKER_MS == 0 and ms > TRACKER_DELAY_MS:
            t_obs = (ms - TRACKER_DELAY_MS) / 1000
            z = target(t_obs) + camera.normal(0, TRACKER_NOISE)
            if camera.random() >= cfg.drop_prob:
                tracker.step(z, t_obs)
        if ms % action_ms == 0:
            cmd = stream.command(now)
            if cfg.tracker and cmd.status != "none":
                # The planner still chooses the target. The tracker says where it is now.
                age = now + cfg.act_ms / 1000 - tracker.t_obs
                ok = age <= cfg.max_age_s
                cmd = Command("run" if ok else "stop", tracker.x if ok else None, age, cmd.chunk_id)
            in_flight.append((ms + cfg.act_ms, cmd))
            if pending is None and stream.remaining_s() * 1000 <= cfg.lead_ms + 1e-6:
                pending = planner.request(ms)
                log.chunks.append((pending[1].chunk_id, pending[1].t_obs, pending[0] / 1000))
        while in_flight and in_flight[0][0] <= ms:
            cmd = in_flight.pop(0)[1]
            log.applied.append((now, cmd))
            if cmd.status != "none":
                setpoint = cmd.setpoint
        if ms % control_ms == 0:
            joint.step(setpoint, control_ms / 1000)
            if now >= WARMUP_S:
                log.errors.append(joint.x - target(now + control_ms / 1000))
    return log


def finite_ages(log: Log) -> list[float]:
    return [c.age_s for _, c in log.applied if math.isfinite(c.age_s)]
