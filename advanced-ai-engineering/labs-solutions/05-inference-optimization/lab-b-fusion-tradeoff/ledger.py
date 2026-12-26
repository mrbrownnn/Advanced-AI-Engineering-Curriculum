"""Reference: fusion cost ledger and rollback rule (Lesson 5.2)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Device:
    launch_us: float = 8.0
    bandwidth_gb_s: float = 400.0
    compile_us: float = 0.0
    register_bytes: float = float("inf")
    slots: int = 10**9
    wave_us: float = 0.0


@dataclass(frozen=True)
class Plan:
    launches: int
    bytes_moved: float
    instances: int = 1
    live_bytes: float = 0.0
    compiles: int = 0


def traffic_us(nbytes, device):
    return nbytes / (device.bandwidth_gb_s * 1e9) * 1e6


def ledger(plan, device, calls=1):
    spilled = max(0.0, plan.live_bytes - device.register_bytes) * plan.instances
    out = {
        "launch": plan.launches * device.launch_us,
        "traffic": traffic_us(plan.bytes_moved, device),
        "spill": traffic_us(2 * spilled, device),
        "schedule": math.ceil(plan.instances / device.slots) * device.wave_us,
        "compile": plan.compiles * device.compile_us / calls,
    }
    out["total"] = sum(out.values())
    return out


def break_even_calls(baseline, candidate, device):
    def split(plan):
        t = ledger(plan, device)
        return t["compile"], t["total"] - t["compile"]
    once_b, each_b = split(baseline)
    once_c, each_c = split(candidate)
    extra, saved = once_c - once_b, each_b - each_c
    if extra < 0:
        return 1 if extra < saved else None   # ahead at call 1, or never ahead at a whole call
    if saved <= 0:
        return None
    return max(1, math.floor(extra / saved) + 1)


def unexplained_us(measured_us, plan, device, calls=1):
    return measured_us - ledger(plan, device, calls)["total"]


def decide(baseline_us, candidate_us, min_saving=0.05, seed=0):
    base, cand = np.asarray(baseline_us, float), np.asarray(candidate_us, float)
    if base.shape != cand.shape or base.ndim != 1 or not len(base):
        raise ValueError("need two equal-length lists of paired timings")
    saving = 1 - cand / base
    pick = np.random.default_rng(seed).integers(0, len(saving), size=(2000, len(saving)))
    lo, hi = np.quantile(np.median(saving[pick], axis=1), [0.025, 0.975])
    return "keep" if lo > min_saving else "rollback" if hi < min_saving else "inconclusive"
