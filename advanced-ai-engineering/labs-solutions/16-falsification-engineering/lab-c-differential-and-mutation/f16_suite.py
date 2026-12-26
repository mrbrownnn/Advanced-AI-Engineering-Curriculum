"""The Lesson 16.4 kill table on the payment service. You write this.

Base system: payments.FIXED. A mutant is a payments.Config. Each test is
test(config) -> bool (True = passes).

Mutants M1..M6 and tests T1..T4 are described in Lesson 16.4. T4 (MR-1) can use
the "dup_late" fault. PROBE is a test of your own, outside T1..T4, that passes on
the base system and fails on M6.
"""
from __future__ import annotations

from dataclasses import replace

from payments import FIXED, open_account, run, transfer

def _one(faults, amount=1):
    return (open_account("B"), transfer("i1", "B", amount, faults))


def _t1(config):
    """Response only: one request is lost, the retry must end OK."""
    return run(_one(("req_lost", "none")), config).client["i1"] == "OK"


def _t2(config):
    """Ledger invariant, no fault."""
    return len(run(_one(("none", "none")), config).ledger) == 1


def _t3(config):
    """The promoted minimized F-16 trace, judged at the receiver."""
    out = run(_one(("ack_lost", "none")), config)
    return len(out.ledger) == 1 and out.client["i1"] != "UNKNOWN"


def _t4(config):
    """MR-1: the same request delivered twice commits once."""
    return len(run(_one(("dup_late", "none")), config).ledger) == 1


MUTANTS: dict = {
    "M1": replace(FIXED, new_id_per_attempt=True),
    "M2": replace(FIXED, dedupe=False),
    "M3": replace(FIXED, max_attempts=1),
    "M4": replace(FIXED, dedupe_by_attempt=True),
    "M5": replace(FIXED, dedupe_as_list=True),
    "M6": replace(FIXED, ack_before_commit=True),
}
TESTS: dict = {"T1": _t1, "T2": _t2, "T3": _t3, "T4": _t4}


def PROBE(config) -> bool:
    out = run(_one(("crash_mid", "none")), config)
    return out.client["i1"] == "OK" and len(out.ledger) == 1
