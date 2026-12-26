"""Append-only task/attempt ledger and task-level outcomes (Lesson 22.1)."""
from __future__ import annotations

from records import Attempt, Task

OUTCOMES = ("rejected", "failed", "invalid", "late", "success")


class Ledger:
    """Immutable linkage: root task -> admission -> attempts -> terminal outcome."""

    def __init__(self, latency_slo_s: float):
        """latency_slo_s: a task finishing after this many seconds is late (== is on time)."""
        self.latency_slo_s = latency_slo_s
        raise NotImplementedError("HINT: what must be looked up by task, and what by attempt?")

    def offer(self, task: Task) -> None:
        """Register a root task before admission. ValueError on a duplicate task_id."""
        raise NotImplementedError("HINT: rejected tasks are still offered tasks")

    def record(self, attempt: Attempt) -> None:
        """Append one attempt. ValueError on: duplicate attempt_id, unknown task,
        or an attempt for a task that was not admitted. Never replace a row."""
        raise NotImplementedError("HINT: a failed row stays when its retry arrives")

    def attempts(self) -> list[Attempt]:
        """All attempts in append order."""
        raise NotImplementedError("HINT: append order")

    def attempts_for(self, task_id: str) -> list[Attempt]:
        """Attempts of one task in append order; the last one is terminal."""
        raise NotImplementedError("HINT: append order")

    def has_attempt(self, attempt_id: str) -> bool:
        raise NotImplementedError("HINT: used by the invoice join")

    def outcome(self, task_id: str) -> str:
        """Exactly one of OUTCOMES, checked in this order:
        "rejected" not admitted; "failed" no attempt or terminal status != "ok";
        "invalid" terminal answer incorrect or policy_ok False;
        "late" latency_s above the SLO; otherwise "success"."""
        raise NotImplementedError("HINT: the success predicate is applied once, at the root task")

    def counts(self) -> dict[str, int]:
        """Keys: every name in OUTCOMES plus "offered", "accepted", "attempts"."""
        raise NotImplementedError("HINT: the outcome counts must add up to offered")
