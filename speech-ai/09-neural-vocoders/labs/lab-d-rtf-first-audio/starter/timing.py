"""Timing with an injectable clock. You write the TODOs. All times are seconds.

`clock` is a function without arguments that returns the current time, such as time.perf_counter.
"""
from __future__ import annotations


def time_calls(call, clock, warmup: int, repeats: int) -> tuple[list[float], list[float]]:
    """(warm-up durations, measured durations). Run call() warmup + repeats times; time every call."""
    raise NotImplementedError("HINT: keep the warm-up times. You need them for BREAK.")


def rtf(compute_s: float, samples: int, sample_rate: int) -> float:
    """Compute time per second of audio."""
    raise NotImplementedError("HINT: below 1 is faster than real time.")


def nearest_rank(values, q: float) -> float:
    """The smallest value with at least a fraction q of all values at or below it, for 0 < q <= 1."""
    raise NotImplementedError("HINT: no interpolation; the answer is one of the values.")


def ready_times(plan, compute_s, hop: int, sample_rate: int) -> list[float]:
    """When each step's audio is ready, if frame i becomes available at (i + 1) * hop / sample_rate.

    A step starts when its last input frame exists AND the previous step is done. compute_s[i] is
    its compute time. ready_times(...)[0] is the time to first audio.
    """
    raise NotImplementedError("HINT: which field of the step names the last frame it needs?")


def playback_gaps(plan, ready_s, hop: int, sample_rate: int) -> list[float]:
    """Silence heard before each step after the first. Playback starts at ready_s[0].

    A step plays when it is ready and the previous one has finished playing. [] for one step.
    """
    raise NotImplementedError("HINT: a gap moves the whole rest of the schedule.")
