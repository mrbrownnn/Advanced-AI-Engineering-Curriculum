"""Endpointing with a silence timeout (Lesson 11.5). You write the bodies. Times in seconds."""
from __future__ import annotations


def end_latency(timeout_s: float, frame_s: float, final_s: float) -> float:
    """The README budget: last speech frame to final transcript."""
    raise NotImplementedError("HINT: Lesson 11.5, three terms.")


class Endpointer:
    """Reads one VAD flag per frame. The first non-speech frame after speech starts the timer at
    its END. The endpoint fires at the end of the first frame at which the timer has reached
    timeout_s. Speech resets the timer. After firing, nothing fires until speech returns."""

    def __init__(self, timeout_s: float, frame_s: float):
        raise NotImplementedError("HINT: two pieces of state are enough.")

    def step(self, is_speech: bool) -> bool:
        """True if the endpoint fires at the end of this frame."""
        raise NotImplementedError("HINT: count silent frames, and compare times with a small tolerance.")


def endpoint_times(flags, timeout_s: float, frame_s: float) -> list[float]:
    """Times at which the endpoint fires, for one flag per frame from time 0."""
    raise NotImplementedError("HINT: you know a frame's flag only at the end of the frame.")


def score_turns(endpoints, turns) -> dict:
    """turns: [(start, end)] truth, in order. Returns

    cutoff_rate: share of turns with at least one endpoint in [start, end)
    latencies:   per turn, first endpoint in [end, next start) minus end; turns without one are left out
    missed_rate: share of turns that were left out
    """
    raise NotImplementedError("HINT: a turn that was cut off still has a real end to detect.")
