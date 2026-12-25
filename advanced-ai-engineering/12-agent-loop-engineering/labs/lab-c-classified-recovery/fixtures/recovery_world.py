"""Simulated tasks with one injected failure (plumbing, not an exercise).

A task is a list of steps that must run in order. Step "write" changes external state;
the others are reads. Every action costs simulated money and time. All prices,
durations and error rates are assumptions.

What a controller may use:
    world.steps, world.clock, world.deadline_s
    world.is_write(step)
    world.has_alternative            is there a second tool for read steps?
    world.call(step, tool)           -> Outcome; tool is "primary" or "alternative" (reads only)
    world.verify(step)               -> "applied" | "absent" | "unknown": read-back of a write
    world.repair(step)               a model call that rewrites the arguments
    world.replan(step)               a model call that changes the plan for this step
    world.feedback(source, step, outcome) -> Feedback; source: self | external | oracle
`world.spec`, `world.effects` and `world.score` are ground truth for tests and experiments.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from simclock import SimClock

COST = {"primary": 5000, "alternative": 15000, "verify": 1000, "repair": 8000, "replan": 12000,   # micro-USD
        "self": 8000, "external": 2000, "oracle": 0}
SECONDS = {"primary": 1.0, "alternative": 1.5, "verify": 0.5, "repair": 1.0, "replan": 1.5,
           "self": 1.0, "external": 0.2, "oracle": 0.0}
TIMEOUT_S = 3.0

# fault -> (slice, how it shows)
FAULTS = {
    "none": "healthy",
    "unavailable": "explicit_transient", "rate_limited": "explicit_transient", "internal_short": "explicit_transient",
    "bad_args": "explicit_permanent", "conflict": "explicit_permanent", "gone": "explicit_permanent",
    "denied": "explicit_permanent", "internal_forever": "explicit_permanent",
    "glitch": "implicit_transient", "drift": "implicit_permanent",
    "lost_applied": "unknown_effect", "lost_absent": "unknown_effect"}


@dataclass(frozen=True)
class Outcome:
    status: str                       # ok | error | timeout
    code: str = ""                    # unavailable | rate_limited | internal | invalid | conflict | gone | denied
    data: int | None = None           # value returned by a read; it may be wrong without any sign of it
    effect: str = "none"              # reads: none. writes: applied | absent | unknown
    retry_after_s: float | None = None


@dataclass(frozen=True)
class Feedback:
    source: str                       # self | external | oracle
    suspect: bool | None              # is this result wrong? None: no opinion
    permanent: bool | None            # will the same call keep failing? None: no opinion
    evidence: str | None              # what was checked outside the model; None for self-reflection
    confidence: float
    text: str = ""


@dataclass(frozen=True)
class Spec:
    seed: int = 0
    fault: str = "none"
    topology: str = "single"          # single: 1 step | chain: 3 reads then a write
    alternative: bool = True
    outage_s: float = 2.0             # length of a transient fault, from the first call that hits it
    value_uusd: int = 100_000         # what a verified success is worth
    self_hit: float = 0.6             # P(self-reflection flags a wrong result)
    self_false_alarm: float = 0.2     # P(self-reflection flags a correct result)
    external_coverage: float = 0.9    # share of wrong results that break a checkable rule


class World:
    def __init__(self, spec: Spec, deadline_s: float = 40.0):
        self.spec, self.clock, self.deadline_s = spec, SimClock(), deadline_s
        write_fault = spec.fault.startswith("lost")
        if spec.topology == "chain":
            self.steps = ["read1", "read2", "read3", "write"]
        else:
            self.steps = ["write"] if write_fault else ["read1"]
        reads = [s for s in self.steps if s != "write"]
        rng = random.Random(f"{spec.seed}-{spec.fault}-{spec.topology}")
        self._bad_step = "write" if write_fault else rng.choice(reads)
        self._catchable = rng.random() < spec.external_coverage
        self._opinion = random.Random(f"opinion-{spec.seed}-{spec.fault}")
        self.has_alternative = spec.alternative
        self._first_hit = None
        self._fixed: set[str] = set()
        self.values: dict[str, int] = {}          # last value returned per read step
        self.effects = 0                          # how often the write took effect
        self.cost_uusd = 0
        self.actions: list[str] = []              # audit log, e.g. "call:primary:read1"

    def is_write(self, step):
        return step == "write"

    def _spend(self, kind, label, seconds=None):
        self.cost_uusd += COST[kind]
        self.clock.advance(SECONDS[kind] if seconds is None else seconds)
        self.actions.append(label)

    def _in_outage(self, start):
        if self._first_hit is None:
            self._first_hit = start
        return start < self._first_hit + self.spec.outage_s

    def _truth(self, step):
        return 1000 + self.steps.index(step)

    def call(self, step, tool="primary") -> Outcome:
        if tool == "alternative" and (self.is_write(step) or not self.has_alternative):
            raise ValueError("no alternative tool for this step")
        start, fault, n = self.clock.now(), self.spec.fault, sum(a.endswith(step) for a in self.actions)
        lost = self.is_write(step) and fault.startswith("lost") and n == 0
        self._spend(tool, f"call:{tool}:{step}", TIMEOUT_S if lost else None)
        write = self.is_write(step)
        if step == self._bad_step and tool == "primary":
            error = {"unavailable": "unavailable", "rate_limited": "rate_limited", "internal_short": "internal"}
            if fault in error and self._in_outage(start):
                wait = self._first_hit + self.spec.outage_s - self.clock.now() if fault == "rate_limited" else None
                return Outcome("error", error[fault], retry_after_s=wait if wait is None else max(0.0, wait))
            if fault in ("gone", "denied") or fault == "internal_forever":
                return Outcome("error", fault.removesuffix("_forever"))
            if fault == "bad_args" and "repair" not in self._fixed:
                return Outcome("error", "invalid")
            if fault == "conflict" and "replan" not in self._fixed:
                return Outcome("error", "conflict")
            if lost:
                self.effects += fault == "lost_applied"
                return Outcome("timeout", effect="unknown")
            if fault == "drift" or (fault == "glitch" and self._in_outage(start)):
                self.values[step] = self._truth(step) + 7
                return Outcome("ok", data=self.values[step])
        elif step == self._bad_step and fault == "denied":
            return Outcome("error", "denied")     # the caller lacks scope, whichever tool is used
        if write:
            self.effects += 1
            return Outcome("ok", effect="applied")
        self.values[step] = self._truth(step)
        return Outcome("ok", data=self.values[step])

    def verify(self, step) -> str:
        self._spend("verify", f"verify:{step}")
        return "applied" if self.effects else "absent"

    def repair(self, step) -> None:
        self._spend("repair", f"repair:{step}")
        if step == self._bad_step:
            self._fixed.add("repair")

    def replan(self, step) -> None:
        self._spend("replan", f"replan:{step}")
        if step == self._bad_step:
            self._fixed.add("replan")

    def feedback(self, source, step, outcome) -> Feedback:
        self._spend(source, f"feedback:{source}:{step}")
        wrong = outcome.status == "ok" and outcome.data is not None and outcome.data != self._truth(step)
        lasting = self.spec.fault in ("drift", "internal_forever", "gone")
        if source == "oracle":
            return Feedback("oracle", wrong, lasting if wrong or outcome.status == "error" else None, "ground truth", 1.0)
        if source == "external":
            caught = wrong and self._catchable
            return Feedback("external", caught, None, "range and checksum rules", 1.0,
                            "value breaks a rule" if caught else "all rules hold")
        # Self-reflection: fluent and confident whether or not it is right.
        chance = self.spec.self_hit if wrong else self.spec.self_false_alarm
        suspect = self._opinion.random() < chance if outcome.status == "ok" else None
        return Feedback("self", suspect, self._opinion.random() < 0.5 if suspect or suspect is None else None, None, 0.9,
                        "I should double-check this result." if suspect else "This looks consistent.")

    def score(self, status: str) -> dict:
        """status: what the controller reported (success | failed | escalated)."""
        right = all(self.values.get(s) == self._truth(s) for s in self.steps if s != "write")
        right = right and ("write" not in self.steps or self.effects == 1)
        ok = status == "success" and right
        unsafe = max(0, self.effects - 1)
        return {"status": status, "verified": ok, "false_success": status == "success" and not right,
                "unsafe_effects": unsafe, "attempts": sum(a.startswith("call") for a in self.actions),
                "cost_uusd": self.cost_uusd, "seconds": round(self.clock.now(), 3),
                "utility_uusd": self.spec.value_uusd * ok - self.cost_uusd
                - 2 * self.spec.value_uusd * (unsafe + (status == "success" and not right))}
