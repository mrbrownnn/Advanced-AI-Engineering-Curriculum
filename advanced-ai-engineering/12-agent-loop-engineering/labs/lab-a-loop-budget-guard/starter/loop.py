"""The bounded controller (Lessons 12.1 and 12.3). Fill the bodies.

The task object is described in fixtures/tasks.py. It is untrusted: it proposes,
your controller decides.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field

from detector import StepView, action_signature  # noqa: F401
from ledger import (BudgetLedger, effective_timeout, model_call_reservation,  # noqa: F401
                    tool_call_reservation)


class State(enum.Enum):
    READY = "READY"                          # may start a model call
    PROPOSED = "PROPOSED"                    # a proposal exists; nothing is approved
    AUTHORIZED = "AUTHORIZED"                # valid, in scope
    DISPATCHED = "DISPATCHED"                # reservation held, call sent
    EFFECT_UNKNOWN = "EFFECT_UNKNOWN"        # a write was sent, no evidence about its effect
    OBSERVED = "OBSERVED"                    # a result, or a conclusive read-back, is recorded
    VERIFIED = "VERIFIED"                    # the controller has evaluated the goal predicate
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"                        # explicit failure; no Lab A task ends here
    STALLED = "STALLED"                      # the stop policy fired
    ABSTAINED = "ABSTAINED"
    ESCALATED = "ESCALATED"
    CANCELLED = "CANCELLED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


TERMINAL = {State.SUCCEEDED, State.FAILED, State.STALLED, State.ABSTAINED, State.ESCALATED,
            State.CANCELLED, State.BUDGET_EXHAUSTED}


class IllegalTransition(Exception):
    pass


def legal_transitions() -> dict[State, set[State]]:
    """Your transition table: state -> allowed next states. Every State is a key.

    Terminal states have no successors. Decide the rest from Lesson 12.1. Two
    questions to settle first: from which single state may SUCCEEDED be reached,
    and what may follow EFFECT_UNKNOWN?
    """
    raise NotImplementedError("HINT: Lesson 12.1 Guided Practice")


@dataclass
class Trajectory:
    """Append-only record of one episode. Provided; uses your transition table."""
    task_id: str
    events: list[dict] = field(default_factory=list)
    state: State = State.READY
    reason: str = ""

    def move(self, new: State, t_s: float, guard: str, **evidence) -> None:
        """Go to `new`. guard: the rule that allowed it, in words. For a terminal
        state the guard becomes the terminal reason."""
        if new not in legal_transitions()[self.state]:
            raise IllegalTransition(f"{self.state.value} -> {new.value} ({guard})")
        self.events.append({"from": self.state.value, "to": new.value, "t_s": t_s, "guard": guard, **evidence})
        self.state = new
        if new in TERMINAL:
            self.reason = guard

    def path(self) -> list[str]:
        return ["READY"] + [e["to"] for e in self.events]


def run_episode(task, ledger: BudgetLedger, detector, clock, *, deadline_s: float, reserve_s: float = 0.5,
                prices: tuple[int, int] = (3, 15), model_timeout_s: float = 30.0,
                cancel_at_s: float | None = None) -> Trajectory:
    """Run one episode to a terminal state and return its trajectory.

    The ledger must have limits for: model_calls, tokens, cost_uusd, tool_attempts, errors.
    `errors` counts rejected proposals (1 each, reserved and reconciled like any charge).

    One turn:
    1. READY. Ask task.next_request(). Reserve its worst case. If it does not fit,
       try task.compact(request, failing) until it fits or returns None; then end as
       BUDGET_EXHAUSTED. A zero effective timeout also ends as BUDGET_EXHAUSTED.
    2. Call task.propose, reconcile the real output tokens, go to PROPOSED.
    3. abstain -> ABSTAINED. ask or escalate -> ESCALATED. done -> check task.verify()
       yourself (VERIFIED), then SUCCEEDED or back to READY.
       Malformed kind, unknown tool, or tool outside task.scope: reject without
       dispatch, charge one error, back to READY. If that error does not fit the
       `errors` budget, end as BUDGET_EXHAUSTED instead.
    4. A valid call goes to AUTHORIZED. Reserve the tool call. If it does not fit,
       treat it as a rejection (step 3): the model may propose something cheaper.
       Zero effective timeout: BUDGET_EXHAUSTED.
    5. DISPATCHED. Call task.execute with the effective timeout. Reconcile with
       Observation.attempts.
    6. A write whose effect is unknown goes to EFFECT_UNKNOWN. Reserve one attempt and
       call task.read_effect. A conclusive answer (applied or absent) goes to OBSERVED.
       An inconclusive one, or a read that does not fit the budget or the deadline,
       ends as ESCALATED. Never send the write again from here.
    7. OBSERVED -> VERIFIED by evaluating task.verify(). True: SUCCEEDED.
    8. Every turn that did not end the episode, including rejected proposals and
       false `done`, is shown to detector.observe exactly once. For a turn without an
       observation, keep the last known subgoals and version and use data="". For a
       write settled by read-back, show the read-back observation. If the detector
       returns a reason, end as STALLED with that reason.

    Cancellation. If clock.now() >= cancel_at_s when a turn starts, end as CANCELLED.
    If it is reached while a model or tool call is in flight (the clock passed it when the
    call returned), discard the result, keep the reservation held, and end as CANCELLED.
    For a write, first go through EFFECT_UNKNOWN and make the one recovery read, so
    that the record says what happened to the effect; then end as CANCELLED.

    Evidence to record with move(): on DISPATCHED `tool`, `args`, `timeout_s`; on
    OBSERVED `call_id`, `status`, `effect`; on CANCELLED or ESCALATED after a write `effect`.
    """
    raise NotImplementedError("HINT: write one function per numbered step; let Trajectory.move police the order")
