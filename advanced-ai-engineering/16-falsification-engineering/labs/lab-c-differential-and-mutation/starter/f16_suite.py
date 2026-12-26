"""The Lesson 16.4 kill table on the payment service. You write this.

Base system: payments.FIXED. A mutant is a payments.Config. Each test is
test(config) -> bool (True = passes).

Mutants M1..M6 and tests T1..T4 are described in Lesson 16.4. T4 (MR-1) can use
the "dup_late" fault. PROBE is a test of your own, outside T1..T4, that passes on
the base system and fails on M6.
"""
from __future__ import annotations

MUTANTS: dict = {}     # {"M1": Config, ... "M6": Config}
TESTS: dict = {}       # {"T1": callable, "T2": ..., "T3": ..., "T4": ...}


def PROBE(config) -> bool:
    raise NotImplementedError("HINT: which instant inside the receiver has no fault in T1..T4?")
