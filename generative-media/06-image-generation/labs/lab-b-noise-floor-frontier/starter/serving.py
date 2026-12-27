"""Component cost model, stage timing, queueing, and the frontier (Lesson GM6.4). You write this file.

All times are milliseconds.
"""
from __future__ import annotations


def image_ms(times, steps: int, *, cfg: bool, b: int = 1, batched: bool = True, guided_steps: int | None = None) -> float:
    """Device time per image for a batch of b images. `times` is a device.Times.

    cfg           two branches per guided step, in one call if batched, else in two calls
    guided_steps  number of steps with guidance; None = all of them. Ignored without cfg.
    """
    raise NotImplementedError("HINT: what is the batch size of one denoiser call in each case?")


def time_stages(device, stages, *, repeats: int, warmup: int) -> dict:
    """Run `stages` in order, warmup + repeats times. Return {stage: [ms, ...]} with `repeats`
    values that contain only that stage's own device work. See device.Accelerator."""
    raise NotImplementedError("HINT: when launch() returns, has the device done the work?")


def fifo_latency(arrival_ms, service_ms):
    """Latency (finish - arrival) of each request on one device, first come first served.

    arrival_ms is sorted. The device serves one request at a time."""
    raise NotImplementedError("HINT: a request starts when it has arrived and the device is free.")


def gain_at(slow_ms, fast_ms, q: float) -> float:
    """Ratio of the two latency quantiles at q (for example 0.5 or 0.99)."""
    raise NotImplementedError("HINT: a ratio of quantiles, not a quantile of ratios.")


def frontier(points: dict) -> list:
    """points: {name: (cost, distance)}, lower is better for both. Return the names that no
    other point dominates, cheapest first. A dominates B if A is no worse on both and
    strictly better on one."""
    raise NotImplementedError("HINT: test every point against every other point.")
