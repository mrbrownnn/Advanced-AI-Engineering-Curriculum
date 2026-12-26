"""Reference: history bookkeeping."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Shape:
    n_steps: int
    n_act: int
    attempts: float
    e_a: int = 6
    e_0: int = 5
    n_sig: int = 0
    m: float = 0.3
    p: float = 6.0
    p_sig: float = 1.0


def estimate(shape: Shape) -> dict:
    attempts = shape.n_steps * shape.n_act * shape.attempts
    events = shape.e_0 + attempts * shape.e_a + shape.n_sig
    kib = events * shape.m + attempts * shape.p + shape.n_sig * shape.p_sig
    return {"attempts": attempts, "events": events, "kib": kib}


def steps_until_limit(shape: Shape, max_events: int, max_kib: float) -> dict:
    fixed = estimate(replace(shape, n_steps=0))
    one = estimate(replace(shape, n_steps=1))
    return {name: math.floor((limit - fixed[key]) / (one[key] - fixed[key]))
            for name, key, limit in (("events", "events", max_events), ("size", "kib", max_kib))}


def replay_seconds(events: float, kib: float, events_per_s: float, mib_per_s: float) -> float:
    return events / events_per_s + kib / 1024 / mib_per_s
