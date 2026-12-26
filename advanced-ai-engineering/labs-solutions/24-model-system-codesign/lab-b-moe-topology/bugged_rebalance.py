"""Redundant copies for hot experts.

Input is the number of calls each expert received in a recent window. The planner first decides
how many copies each expert gets, then packs the copies onto devices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plan:
    placement: list[list[int]]      # placement[e]: devices holding expert e
    expected_load: np.ndarray       # calls per device the planner expects

    @property
    def expected_gamma(self) -> float:
        return float(self.expected_load.max() / self.expected_load.mean())


def plan_copies(calls: np.ndarray, extra: int, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Give `extra` additional copies, one at a time, to the expert whose copies are busiest.

    Returns (copies per expert, calls per copy). No expert gets more than `most` copies.
    """
    copies = np.ones(len(calls), int)
    per_copy = calls.astype(float)
    for _ in range(extra):
        e = int(np.argmax(np.where(copies < most, per_copy, -1.0)))
        copies[e] += 1
        per_copy[e] = calls[e] / copies[e]
    return copies, per_copy


def rebalance(calls: np.ndarray, devices: int, slots: int) -> Plan:
    """Fill devices * slots places: busiest copies first, each onto the least loaded device
    that has a free slot and does not hold the expert yet."""
    extra = devices * slots - len(calls)
    if extra < 0:
        raise ValueError("not enough slots for one copy of every expert")
    copies, per_copy = plan_copies(calls, extra, devices)
    load, free = np.zeros(devices), np.full(devices, slots)
    placement: list[list[int]] = [[] for _ in calls]
    for e in np.argsort(-per_copy, kind="stable"):
        for _ in range(copies[e]):
            usable = free > 0
            usable[placement[e]] = False
            if not usable.any():
                break               # an expert may end with fewer copies, never with none
            d = int(np.argmin(np.where(usable, load, np.inf)))
            placement[e].append(d)
            load[d] += per_copy[e]
            free[d] -= 1
    return Plan(placement, load)
