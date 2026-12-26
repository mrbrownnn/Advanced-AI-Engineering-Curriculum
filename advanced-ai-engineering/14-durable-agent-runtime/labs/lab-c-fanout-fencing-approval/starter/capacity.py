"""History bookkeeping identities of Lesson 14.4. Sizes in KiB, times in seconds."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    n_steps: int
    n_act: int
    attempts: float      # mean attempts per activity
    e_a: int = 6         # events per attempt
    e_0: int = 5         # fixed events per run
    n_sig: int = 0
    m: float = 0.3       # metadata per event
    p: float = 6.0       # payload per attempt (0.2 with references)
    p_sig: float = 1.0


def estimate(shape: Shape) -> dict:
    """{"attempts": N_a, "events": H, "kib": B}."""
    raise NotImplementedError("HINT: attempts multiply; events and bytes are per attempt")


def steps_until_limit(shape: Shape, max_events: int, max_kib: float) -> dict:
    """Largest whole n_steps that stays within each limit: {"events": s1, "size": s2}."""
    raise NotImplementedError("HINT: fixed part plus a per-step part")


def replay_seconds(events: float, kib: float, events_per_s: float, mib_per_s: float) -> float:
    raise NotImplementedError("HINT: watch the units")
