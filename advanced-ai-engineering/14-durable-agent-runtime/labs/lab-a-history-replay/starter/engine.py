"""The durable parts: client requests and the workflow task. All writes go through
`history.append`, and every append is a place where the process can die.
"""
from __future__ import annotations

from sim import History, World


def start(history: History, input: dict) -> str:
    """Start the run. Returns "started", or "exists" if it was already started.

    A client that saw no acknowledgement calls this again; there must be one run."""
    raise NotImplementedError("HINT: no acknowledgement does not mean no commit (Lesson 14.1, S1/S2)")


def signal(history: History, signal_id: str, payload: dict) -> str:
    """Append SignalReceived. Returns "accepted", or "duplicate" for a known signal_id."""
    raise NotImplementedError("HINT: what identity survives the client's retry? (cases T1/T2)")


def run_task(workflow, history: History, world: World) -> str:
    """Advance the started workflow until it completes; return "completed".

    May be called any number of times, after a crash at any boundary, or after the
    workflow already completed. Rules:
      * record a command before acting on it;
      * a Step calls world.call(name, args, key) with a key that is the same on every
        attempt of that step and different between steps and workflows;
      * a Record calls fn() and appends Recorded; the workflow only sees the value
        that history holds;
      * a Timer stores fire_at = now + seconds in TimerStarted; after a restart wait
        only for what is left (world.clock.advance), then append TimerFired;
      * append Completed exactly once.
    """
    raise NotImplementedError("HINT: replay, look at the frontier, make one durable move, repeat")
