"""Append-only task/attempt ledger and task-level outcomes."""
from __future__ import annotations

from records import Attempt, Task

OUTCOMES = ("rejected", "failed", "invalid", "late", "success")


class Ledger:
    def __init__(self, latency_slo_s: float):
        self.latency_slo_s = latency_slo_s
        self._tasks: dict[str, Task] = {}
        self._attempts: dict[str, Attempt] = {}
        self._by_task: dict[str, list[str]] = {}

    def offer(self, task: Task) -> None:
        if task.task_id in self._tasks:
            raise ValueError(f"task {task.task_id} already offered")
        self._tasks[task.task_id] = task
        self._by_task[task.task_id] = []

    def record(self, attempt: Attempt) -> None:
        if attempt.attempt_id in self._attempts:
            raise ValueError(f"attempt {attempt.attempt_id} already recorded")
        task = self._tasks.get(attempt.task_id)
        if task is None:
            raise ValueError(f"attempt for unknown task {attempt.task_id}")
        if not task.admitted:
            raise ValueError(f"attempt for rejected task {attempt.task_id}")
        self._attempts[attempt.attempt_id] = attempt
        self._by_task[attempt.task_id].append(attempt.attempt_id)

    def attempts(self) -> list[Attempt]:
        return list(self._attempts.values())

    def attempts_for(self, task_id: str) -> list[Attempt]:
        return [self._attempts[a] for a in self._by_task[task_id]]

    def has_attempt(self, attempt_id: str) -> bool:
        return attempt_id in self._attempts

    def outcome(self, task_id: str) -> str:
        if not self._tasks[task_id].admitted:
            return "rejected"
        rows = self.attempts_for(task_id)
        if not rows or rows[-1].status != "ok":
            return "failed"
        last = rows[-1]
        if not (last.correct and last.policy_ok):
            return "invalid"
        if last.latency_s > self.latency_slo_s:
            return "late"
        return "success"

    def counts(self) -> dict[str, int]:
        c = {name: 0 for name in OUTCOMES}
        for task_id in self._tasks:
            c[self.outcome(task_id)] += 1
        c["offered"] = len(self._tasks)
        c["accepted"] = c["offered"] - c["rejected"]
        c["attempts"] = len(self._attempts)
        return c
