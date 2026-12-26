"""Pure parts of the runtime: the reducer and replay. No I/O, no clock, no randomness.

History events (dicts, see sim.History); `step` numbers the workflow's commands from 1:

    Started        {input}
    StepScheduled  {step, name, args}      StepCompleted {step, result}
    TimerStarted   {step, seconds, fire_at} TimerFired   {step}
    Recorded       {step, kind, value}     (command and result in one event)
    SignalReceived {signal_id, payload}
    Completed      {result}
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class NondeterminismError(Exception):
    """The candidate code and the history disagree.

    `position` is the 1-based index of the first recorded command event the code
    disagrees with.
    """

    def __init__(self, position: int, recorded: Any, emitted: Any):
        super().__init__(f"history event e{position}: recorded {recorded!r}, code emitted {emitted!r}")
        self.position, self.recorded, self.emitted = position, recorded, emitted


@dataclass
class Next:
    """What replay found at the frontier of the history.

    status: "new"      the code emits `command` and history has no event for it yet;
            "pending"  the command is recorded but its result is not;
            "done"     the code returned `result`.
    step:   command number (for "done": number of commands emitted).
    """
    status: str
    step: int
    command: Any = None
    result: Any = None


def reduce(state: dict, event: dict) -> dict:
    """Return the next state from (state, event) only. Never mutate `state`.

    Started        -> status="running"
    StepScheduled  -> pending=step        TimerStarted -> pending=step
    StepCompleted  -> step=step, pending removed    TimerFired -> the same
    Recorded       -> step=step
    SignalReceived -> signals = sorted list of signal_ids seen
    Completed      -> status="completed"
    Keys that do not apply yet are absent (the empty history gives {}).
    """
    raise NotImplementedError("HINT: a reducer reads its two arguments and nothing else (Lesson 14.1)")


def fold(events: list[dict], state: dict | None = None) -> dict:
    """Apply `reduce` left to right, starting from `state` (default: {})."""
    raise NotImplementedError("HINT: s_n = F(s_{n-1}, e_n)")


def replay(workflow, events: list[dict], env) -> Next:
    """Run `workflow(Ctx(env), input)` against the history and report the frontier.

    `input` comes from the Started event. For the n-th command the code yields:
      * no command event with step n      -> Next("new", n, command). Do NOT call
                                             a Record's fn here; the caller does.
      * the event is a different kind, or has a different name/args (Step), seconds
        (Timer) or kind (Record)          -> raise NondeterminismError
      * the result event is missing       -> Next("pending", n, command)
      * otherwise send the recorded result into the generator and continue.
        TimerFired sends None.
    If the code returns while the history holds commands it never emitted, or a
    Completed event records a different result, that is also a divergence.
    """
    raise NotImplementedError("HINT: drive the generator with send(); history answers, the code asks")
