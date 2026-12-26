"""Synthetic paired quality suite (given, do not edit). NOT a model and NOT measurements.

Assumed behaviour: each item needs some number of decoder positions to keep its evidence.
Below that the answer degrades to a guess. The slices differ in how much they need.
Pruning keeps half the positions, chosen early; in "late_evidence" items the needed
region is often only known late and gets dropped. All of this is an input assumption.
"""
from __future__ import annotations

import math
import random

SLICES = {"general": 150, "small_print": 700, "chart": 450, "late_evidence": 300}
TRAFFIC = {"general": 0.7, "small_print": 0.1, "chart": 0.1, "late_evidence": 0.1}
SETTINGS = {  # name: (decoder positions, pruning)
    "px200704": (252, False), "px401408": (480, False), "px1003520": (1222, False),
    "px12845056": (2691, False), "px12845056_pruned": (1345, True),
}
BASELINE = "px12845056"


def make_suite(n_per_slice: int, seed: int) -> dict:
    """Returns {slice: {setting: [0/1 per item]}}; index i is the same item in every setting."""
    rng = random.Random(seed)
    out = {}
    for name, need_median in SLICES.items():
        res = {k: [] for k in SETTINGS}
        for _ in range(n_per_slice):
            need = need_median * math.exp(rng.gauss(0, 0.6))
            u, late_drop = rng.random(), rng.random()
            for setting, (positions, pruned) in SETTINGS.items():
                kept = positions >= need
                if pruned and name == "late_evidence" and late_drop < 0.3:
                    kept = False
                res[setting].append(int(u < (0.9 if kept else 0.3)))
        out[name] = res
    return out
