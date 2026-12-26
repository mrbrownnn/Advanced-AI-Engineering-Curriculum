"""Reference: forward-recovery saga."""
from __future__ import annotations

from dataclasses import dataclass, field

from sim import History


@dataclass(frozen=True)
class StepSpec:
    action: str
    compensation: str | None = None
    correction: str | None = None


@dataclass
class SagaResult:
    state: str
    compensated: list[str] = field(default_factory=list)
    irreversible: list[str] = field(default_factory=list)
    manual: list[str] = field(default_factory=list)


MAX_TRIES = 3


def _perform(journal: History, service, saga_id: str, action: str, compensation: str | None) -> str:
    """"ok", "failed" or "unknown", from the journal if already resolved."""
    key = f"{saga_id}/{action}"
    events = journal.events
    for e in events:
        if e["type"] == "ActionResolved" and e["key"] == key:
            return e["status"]
    recorded = any(e["type"] == "IntentRecorded" and e["key"] == key for e in events)
    if not recorded:
        journal.append("IntentRecorded", key=key, action=action, compensation=compensation)
    status = None
    if recorded:  # a previous process may have executed it
        found = service.query(key)
        if found == "unavailable":
            return "unknown"
        status = {"committed": "ok", "failed": "failed"}.get(found)
    for _ in range(MAX_TRIES):
        if status:
            break
        reply = service.execute(key, action)
        if reply != "timeout":
            status = reply
            break
        found = service.query(key)
        if found == "unavailable":
            return "unknown"
        status = {"committed": "ok", "failed": "failed"}.get(found)
    if not status:
        return "unknown"
    journal.append("ActionResolved", key=key, status=status)
    return status


def _finish(journal: History, result: SagaResult) -> SagaResult:
    if not any(e["type"] == "SagaState" and e["state"] == result.state for e in journal.events):
        journal.append("SagaState", state=result.state)
    return result


def run_saga(saga_id: str, steps: list[StepSpec], journal: History, service) -> SagaResult:
    done: list[StepSpec] = []
    for step in steps:
        status = _perform(journal, service, saga_id, step.action, step.compensation or step.correction)
        if status == "unknown":
            return _finish(journal, SagaResult("manual_recovery", manual=[step.action]))
        if status == "failed":
            break
        done.append(step)
    else:
        return _finish(journal, SagaResult("completed"))

    if not any(e["type"] == "SagaState" for e in journal.events):
        journal.append("SagaState", state="compensation_pending")
    result = SagaResult("compensated")
    for step in reversed(done):
        action = step.compensation or step.correction
        if step.correction:
            result.irreversible.append(step.action)
        if action is None:
            continue
        if _perform(journal, service, saga_id, action, None) != "ok":
            result.manual.append(action)
        elif step.compensation:
            result.compensated.append(action)
    if result.manual:
        result.state = "partially_compensated" if result.compensated else "compensation_failed"
    return _finish(journal, result)
