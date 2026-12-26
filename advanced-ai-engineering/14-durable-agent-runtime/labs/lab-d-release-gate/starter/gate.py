"""Replay release gate. Lesson 14.6. Uses your Lab A `replay` and `run_task`."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    history_id: str
    version: int
    state: str
    replay_ok: bool
    divergence_at: int | None   # 1-based position of the first mismatch
    final_events: int | None    # history length if the candidate finishes the run
    supported: bool             # replay_ok and final_events <= limit


@dataclass
class Decision:
    allow: bool
    stranded: list[str]         # ids routed to the candidate that are not supported
    stranded_fraction: float    # over all rows given


def check_history(entry: dict, candidate, limit: int) -> Row:
    """`entry` is a corpus item. Replay it under `candidate`. If replay passes, finish
    the run on a COPY of the history (sim.History.from_events, sim.World) and record
    the final length. Do not modify `entry`."""
    raise NotImplementedError("HINT: passing replay today says nothing about the limit tomorrow")


def release_decision(rows: list[Row], routing: dict[int, str]) -> Decision:
    """routing[version] is "candidate" (default) or "old" (stays on old workers).
    Allow only if no history routed to the candidate is unsupported."""
    raise NotImplementedError("HINT: most histories passing is not a pass")


def can_retire(version: int, runs: list[dict]) -> bool:
    """runs: {"version", "open", "needs_code"} (needs_code: may still be reset or
    queried). Old workers may go only when no run of `version` is open or needs them."""
    raise NotImplementedError("HINT: Lesson 14.6 Independent Practice (a)")
