"""Timing helpers (Lessons GM4.3 and GM4.4). You write the TODOs. Times are seconds."""
from __future__ import annotations

import math


def measure(fn, clock, synchronize, warmup: int = 2, repeats: int = 5) -> list[float]:
    """Seconds taken by each of `repeats` calls of fn(), after `warmup` calls that are not reported.

    fn may only queue work on a device and return early. synchronize() blocks until the
    queue is empty. A sample must cover the work of its own call: all of it, and nothing
    that was queued before it.
    """
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        synchronize()
        start = clock()
        fn()
        synchronize()
        samples.append(clock() - start)
    return samples


def local_exponents(sizes, seconds) -> list[float]:
    """Slope of log(seconds) against log(size) between each pair of neighbours; one value fewer than the input.

    1.0 means that time grows in proportion to size, 2.0 that it grows with the square.
    """
    points = list(zip(sizes, seconds))
    return [math.log(t2 / t1) / math.log(n2 / n1) for (n1, t1), (n2, t2) in zip(points, points[1:])]


def vae_share(step_seconds: float, steps: int, vae_seconds: float) -> float:
    """Decode time as a fraction of the whole image time. step_seconds includes every guidance branch."""
    return vae_seconds / (steps * step_seconds + vae_seconds)


def fraction_of_peak(flops: float, seconds: float, peak_flops_per_second: float) -> float:
    """Achieved FLOP/s divided by the device peak."""
    return flops / seconds / peak_flops_per_second
