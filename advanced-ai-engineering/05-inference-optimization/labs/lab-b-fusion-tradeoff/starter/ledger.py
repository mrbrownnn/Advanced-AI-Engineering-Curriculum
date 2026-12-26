"""The Lesson 5.2 fusion cost ledger and a rollback rule. You write this file.

All times are microseconds (us). The ledger is arithmetic on assumed device
numbers. It explains a measurement or fails to; it never replaces one.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Device:
    """Assumed numbers for a made-up device. Change them and state that you did."""
    launch_us: float = 8.0             # per kernel launch
    bandwidth_gb_s: float = 400.0      # 1 GB = 1e9 bytes
    compile_us: float = 0.0            # per compile event
    register_bytes: float = float("inf")  # per program instance
    slots: int = 10**9                 # instances that run at the same time
    wave_us: float = 0.0               # to schedule one full or partial set of slots


@dataclass(frozen=True)
class Plan:
    """What one call of one candidate does."""
    launches: int
    bytes_moved: float                 # loads plus stores
    instances: int = 1                 # summed over launches
    live_bytes: float = 0.0            # peak live values per instance
    compiles: int = 0


def traffic_us(nbytes: float, device: Device) -> float:
    """Time to move nbytes at the device's effective bandwidth."""
    raise NotImplementedError("HINT: check the units on the Lesson 5.2 number 8e6 B -> 20 us.")


def ledger(plan: Plan, device: Device, calls: int = 1) -> dict[str, float]:
    """Return us per call: launch, traffic, spill, schedule, compile, total.

    spill:    live bytes above register_bytes are stored once and loaded once, in
              every instance, at the device bandwidth.
    schedule: wave_us for each wave of up to `slots` instances.
    compile:  compile events happen once and are shared by `calls` calls.
    total:    the sum of the other five.
    """
    raise NotImplementedError("HINT: one line per term. A spilled byte crosses the memory boundary how often?")


def break_even_calls(baseline: Plan, candidate: Plan, device: Device) -> int | None:
    """Smallest number of calls at which candidate's total is strictly lower.

    None if it never becomes lower. Both plans pay for their own compiles.
    """
    raise NotImplementedError("HINT: split each side into a one-time cost and a per-call cost.")


def unexplained_us(measured_us: float, plan: Plan, device: Device, calls: int = 1) -> float:
    """Measured time that the ledger does not account for (may be negative)."""
    raise NotImplementedError("HINT: Lesson 5.2 does this for a 30 us measurement.")


def decide(baseline_us, candidate_us, min_saving: float = 0.05, seed: int = 0) -> str:
    """Rollback criterion for one shape from paired warm timings (same length).

    saving_i = 1 - candidate_i / baseline_i. Take a 95% percentile bootstrap
    interval (2000 resamples of the pairs) of the MEDIAN saving.
    "keep"          the whole interval is above min_saving
    "rollback"      the whole interval is below min_saving
    "inconclusive"  otherwise
    """
    raise NotImplementedError("HINT: resample pair indices, never the two arms separately.")
