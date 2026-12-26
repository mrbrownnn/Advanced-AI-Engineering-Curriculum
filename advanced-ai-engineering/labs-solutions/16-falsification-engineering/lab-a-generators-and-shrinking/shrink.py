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

from dataclasses import dataclass, field, replace

from generators import in_domain
from oracle import violations
from payments import ALL_FAULTS, BUGGY, run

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
    for op in order:
        if op == "delete":
            for i in reversed(range(len(trace))):
                yield f"delete step {i + 1}", trace[:i] + trace[i + 1:]
            continue
        for i, s in enumerate(trace):
            if s.kind != "transfer":
                continue

            def edit(**changes):
                return trace[:i] + (replace(s, **changes),) + trace[i + 1:]

            if op == "fault":
                for a, fault in enumerate(s.faults):
                    for simpler in ALL_FAULTS[:ALL_FAULTS.index(fault)]:
                        faults = s.faults[:a] + (simpler,) + s.faults[a + 1:]
                        yield f"step {i + 1} attempt {a + 1} {fault}->{simpler}", edit(faults=faults)
            elif op == "cancel" and s.cancel_after:
                yield f"step {i + 1} drop cancel", edit(cancel_after=0)
            elif op == "amount" and s.amount != 1:
                yield f"step {i + 1} amount {s.amount}->1", edit(amount=1)


def _loop(trace, order, judge) -> ShrinkResult:
    result = ShrinkResult(trace)
    progressed = True
    while progressed:
        progressed = False
        for op, candidate in candidates(result.trace, order):
            verdict = judge(candidate)
            result.log.append({"op": op, "verdict": verdict, "candidate": candidate})
            result.predicate_calls += 1
            if verdict == "accepted":
                result.trace, progressed = candidate, True
                result.accepted += 1
                break
    return result


def shrink(trace, target, config=BUGGY, order=ORDER, execute=run,
           domain=in_domain) -> ShrinkResult:
    """Minimize `trace` while it stays in the domain and still shows `target`.

    target is an oracle.Signature. A candidate is accepted only when it is in the
    domain AND target is among oracle.violations(execute(candidate, config)).
    domain(trace) -> bool; by default generators.in_domain (Lab D passes a wider
    one). Check the domain before executing. Raise ValueError if the starting trace
    does not show target.
    """
    if not domain(trace) or target not in violations(execute(trace, config)):
        raise ValueError("the starting trace does not show the target signature")

    def judge(candidate):
        if not domain(candidate):
            return "out_of_domain"
        found = violations(execute(candidate, config))
        if not found:
            return "no_failure"
        return "accepted" if target in found else "different_signature"

    return _loop(trace, order, judge)


def shrink_any_failure(trace, config=BUGGY, order=ORDER, execute=run) -> ShrinkResult:
    """The naive shrinker, built to show what goes wrong.

    Accepts any candidate whose execution has a harness error OR any violation.
    No domain check.
    """
    def judge(candidate):
        out = execute(candidate, config)
        return "accepted" if out.harness_error or violations(out) else "no_failure"

    return _loop(trace, order, judge)


def replay(trace, target, n: int = 20, config=BUGGY, execute=run) -> int:
    """Execute n times; return how many runs show target."""
    return sum(target in violations(execute(trace, config)) for _ in range(n))
