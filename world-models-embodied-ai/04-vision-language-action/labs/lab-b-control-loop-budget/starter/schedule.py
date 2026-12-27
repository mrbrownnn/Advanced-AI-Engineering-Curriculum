"""When each chunk of actions runs, and how old its observation is.

Times are seconds from the start of the first call. One chunk holds `chunk` actions, and each
action runs for 1 / hz seconds. Only one call runs at a time.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    observed: float      # the camera frame is taken and the call starts
    ready: float         # the call ends
    start: float         # the first action of the chunk starts
    idle: float          # time the controller had no action just before `start` (0 for the first chunk)


def run(calls, chunk: int, hz: float, mode: str, lead: float | None = None) -> list[Chunk]:
    """One Chunk per entry of `calls` (the duration of each call in seconds).

    The first call starts at 0 and its chunk starts as soon as it is ready.
    "blocking": the next call starts when the current chunk has finished executing.
    "overlapped", lead None: the next call starts when the current chunk starts executing.
    "overlapped", lead given: it starts `lead` seconds before the current chunk ends, but never
    before the current chunk starts.
    A new chunk never interrupts the one that is running. A late chunk starts when it is ready.
    Any other mode raises ValueError.
    """
    raise NotImplementedError("HINT: for each chunk, two events must both have happened before it can start.")


def action_times(chunks: list[Chunk], chunk: int, hz: float) -> tuple[list[float], list[float]]:
    """(observed, executed) for every single action in order: its camera frame time and its start time."""
    raise NotImplementedError("HINT: all actions of a chunk share one observation, but not one start time.")


def summary(chunks: list[Chunk], chunk: int, hz: float) -> dict[str, float]:
    """Needs at least 2 chunks. The clock runs from the first action's start to the last action's end.

    rate: actions executed per second.
    late_share: share of chunks, without the first, that had idle > 1e-9.
    late_per_minute: the same late chunks per minute of that time. These are the deadline misses.
    idle_share: idle time divided by that time.
    mean_age: mean over actions of (start of the action - its observation).
    max_age: the largest age at the END of an action, as in the worked example of Lesson WM4.4.
    """
    raise NotImplementedError("HINT: startup is not a deadline miss, so leave the first call out of the clock.")
