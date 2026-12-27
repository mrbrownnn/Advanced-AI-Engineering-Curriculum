"""Timing helpers (Lessons GM4.3 and GM4.4). You write the TODOs. Times are seconds."""
from __future__ import annotations

import math


def measure(fn, clock, synchronize, warmup: int = 2, repeats: int = 5) -> list[float]:
    """Seconds taken by each of `repeats` calls of fn(), after `warmup` calls that are not reported.

    fn may only queue work on a device and return early. synchronize() blocks until the
    queue is empty. A sample must cover the work of its own call: all of it, and nothing
    that was queued before it.
    """
    raise NotImplementedError("HINT: what is still in the queue when you read the clock, before and after the call?")


def local_exponents(sizes, seconds) -> list[float]:
    """Slope of log(seconds) against log(size) between each pair of neighbours; one value fewer than the input.

    1.0 means that time grows in proportion to size, 2.0 that it grows with the square.
    """
    raise NotImplementedError("HINT: ratio of logs, using neighbours only.")


def vae_share(step_seconds: float, steps: int, vae_seconds: float) -> float:
    """Decode time as a fraction of the whole image time. step_seconds includes every guidance branch."""
    raise NotImplementedError("HINT: the decode runs once per image, the step runs many times.")


def fraction_of_peak(flops: float, seconds: float, peak_flops_per_second: float) -> float:
    """Achieved FLOP/s divided by the device peak."""
    raise NotImplementedError("HINT: FLOPs over seconds, then over the peak.")
