"""Signature-preserving shrinker and the deliberately naive one. You write these.

Candidate order (Lesson 16.2). Generate candidates in this order, take the first
accepted one, then start again from the top:
    "delete"  remove one step, last step first
    "fault"   for each transfer, for each attempt, replace its fault by a simpler
              one, simplest first, in payments.ALL_FAULTS order
              (none < req_lost < ack_lost < crash_mid < dup_late)
    "cancel"  set a non-zero cancel_after to 0
    "amount"  set an amount to 1
Stop when a full pass accepts nothing. `order` selects and orders these four.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from payments import BUGGY, run

VERDICTS = ("accepted", "out_of_domain", "no_failure", "different_signature")
ORDER = ("delete", "fault", "cancel", "amount")


@dataclass
class ShrinkResult:
    trace: tuple                                   # the minimized trace
    log: list = field(default_factory=list)        # one {"op", "verdict", "candidate"} per candidate
    predicate_calls: int = 0                       # == len(log)
    accepted: int = 0


def candidates(trace, order=ORDER):
    """Yield (op description, smaller trace) pairs, in the order above."""
    raise NotImplementedError("HINT: a generator; dataclasses.replace builds an edited Step")


def shrink(trace, target, config=BUGGY, order=ORDER, execute=run,
           domain=None) -> ShrinkResult:
    """Minimize `trace` while it stays in the domain and still shows `target`.

    target is an oracle.Signature. A candidate is accepted only when it is in the
    domain AND target is among oracle.violations(execute(candidate, config)).
    domain(trace) -> bool; None means generators.in_domain (Lab D passes a wider
    one). Check the domain before executing. Raise ValueError if the starting trace
    does not show target.
    """
    raise NotImplementedError("HINT: three different reasons to reject; record which one")


def shrink_any_failure(trace, config=BUGGY, order=ORDER, execute=run) -> ShrinkResult:
    """The naive shrinker, built to show what goes wrong.

    Accepts any candidate whose execution has a harness error OR any violation.
    No domain check.
    """
    raise NotImplementedError("HINT: the same loop with a much weaker acceptance rule")


def replay(trace, target, n: int = 20, config=BUGGY, execute=run) -> int:
    """Execute n times; return how many runs show target."""
    raise NotImplementedError("HINT: count, do not stop at the first success")
