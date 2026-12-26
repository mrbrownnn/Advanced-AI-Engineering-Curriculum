"""Reference: client requests and the workflow task."""
from __future__ import annotations

from replay import replay
from sim import History, Step, Timer, World


def start(history: History, input: dict) -> str:
    if any(e["type"] == "Started" for e in history.events):
        return "exists"
    history.append("Started", input=input)
    return "started"


def signal(history: History, signal_id: str, payload: dict) -> str:
    if any(e["type"] == "SignalReceived" and e["signal_id"] == signal_id for e in history.events):
        return "duplicate"
    history.append("SignalReceived", signal_id=signal_id, payload=payload)
    return "accepted"


def run_task(workflow, history: History, world: World) -> str:
    while True:
        events = history.events
        frontier = replay(workflow, events, world)
        command, step = frontier.command, frontier.step
        if frontier.status == "done":
            if not any(e["type"] == "Completed" for e in events):
                history.append("Completed", result=frontier.result)
            return "completed"
        if frontier.status == "new":
            if isinstance(command, Step):
                history.append("StepScheduled", step=step, name=command.name, args=command.args)
            elif isinstance(command, Timer):
                history.append("TimerStarted", step=step, seconds=command.seconds,
                               fire_at=world.clock.now() + command.seconds)
            else:
                history.append("Recorded", step=step, kind=command.kind, value=command.fn())
        elif isinstance(command, Step):
            result = world.call(command.name, command.args, key=f"{history.workflow_id}/{step}")
            history.append("StepCompleted", step=step, result=result)
        else:
            fire_at = next(e["fire_at"] for e in events
                           if e["type"] == "TimerStarted" and e["step"] == step)
            world.clock.advance(fire_at - world.clock.now())
            history.append("TimerFired", step=step)
