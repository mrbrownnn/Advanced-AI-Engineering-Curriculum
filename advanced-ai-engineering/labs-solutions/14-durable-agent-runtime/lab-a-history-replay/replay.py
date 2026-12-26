"""Reference: reducer and replay."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sim import Ctx, Record, Step, Timer


class NondeterminismError(Exception):
    def __init__(self, position: int, recorded: Any, emitted: Any):
        super().__init__(f"history event e{position}: recorded {recorded!r}, code emitted {emitted!r}")
        self.position, self.recorded, self.emitted = position, recorded, emitted


@dataclass
class Next:
    status: str
    step: int
    command: Any = None
    result: Any = None


def reduce(state: dict, event: dict) -> dict:
    new = dict(state)
    kind = event["type"]
    if kind == "Started":
        new["status"] = "running"
    elif kind in ("StepScheduled", "TimerStarted"):
        new["pending"] = event["step"]
    elif kind in ("StepCompleted", "TimerFired"):
        new.pop("pending", None)
        new["step"] = event["step"]
    elif kind == "Recorded":
        new["step"] = event["step"]
    elif kind == "SignalReceived":
        new["signals"] = sorted({*new.get("signals", []), event["signal_id"]})
    elif kind == "Completed":
        new["status"] = "completed"
    return new


def fold(events: list[dict], state: dict | None = None) -> dict:
    state = dict(state or {})
    for event in events:
        state = reduce(state, event)
    return state


def _matches(command: Any, event: dict) -> bool:
    if isinstance(command, Step):
        return (event["type"] == "StepScheduled" and event["name"] == command.name
                and event["args"] == command.args)
    if isinstance(command, Timer):
        return event["type"] == "TimerStarted" and event["seconds"] == command.seconds
    return event["type"] == "Recorded" and event["kind"] == command.kind


def replay(workflow, events: list[dict], env) -> Next:
    commands, results, completed = {}, {}, None
    for position, event in enumerate(events, 1):
        kind = event["type"]
        if kind in ("StepScheduled", "TimerStarted", "Recorded"):
            commands[event["step"]] = (position, event)
        if kind == "StepCompleted":
            results[event["step"]] = event["result"]
        elif kind == "TimerFired":
            results[event["step"]] = None
        elif kind == "Recorded":
            results[event["step"]] = event["value"]
        elif kind == "Completed":
            completed = (position, event["result"])

    generator = workflow(Ctx(env), events[0]["input"])
    step, value = 0, None
    while True:
        try:
            command = generator.send(value)
        except StopIteration as stop:
            extra = sorted(n for n in commands if n > step)
            if extra:
                position, event = commands[extra[0]]
                raise NondeterminismError(position, event, "return")
            if completed and completed[1] != stop.value:
                raise NondeterminismError(completed[0], completed[1], stop.value)
            return Next("done", step, result=stop.value)
        step += 1
        assert isinstance(command, (Step, Timer, Record))
        if step not in commands:
            if completed:
                raise NondeterminismError(completed[0], "Completed", command)
            return Next("new", step, command)
        position, event = commands[step]
        if not _matches(command, event):
            raise NondeterminismError(position, event, command)
        if step not in results:
            return Next("pending", step, command)
        value = results[step]
