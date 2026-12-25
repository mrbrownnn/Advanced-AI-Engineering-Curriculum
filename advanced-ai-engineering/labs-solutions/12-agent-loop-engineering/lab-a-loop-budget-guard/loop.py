"""The bounded controller (Lessons 12.1 and 12.3).

The task object is described in fixtures/tasks.py. It is untrusted: it proposes,
your controller decides.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field

from detector import StepView, action_signature
from ledger import (BudgetLedger, effective_timeout, model_call_reservation,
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
    S = State
    table = {s: set() for s in S}
    table[S.READY] = {S.PROPOSED, S.CANCELLED, S.BUDGET_EXHAUSTED, S.STALLED}
    table[S.PROPOSED] = {S.AUTHORIZED, S.VERIFIED, S.READY, S.ABSTAINED, S.ESCALATED, S.FAILED,
                         S.CANCELLED, S.BUDGET_EXHAUSTED}
    table[S.AUTHORIZED] = {S.DISPATCHED, S.READY, S.CANCELLED, S.BUDGET_EXHAUSTED}
    table[S.DISPATCHED] = {S.OBSERVED, S.EFFECT_UNKNOWN, S.CANCELLED}
    table[S.EFFECT_UNKNOWN] = {S.OBSERVED, S.ESCALATED, S.CANCELLED}
    table[S.OBSERVED] = {S.VERIFIED, S.CANCELLED}
    table[S.VERIFIED] = {S.SUCCEEDED, S.READY, S.FAILED}
    return table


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
    traj = Trajectory(task.id)
    known = (0, 0)  # last subgoals and version reported by the environment

    def move(state, guard, **evidence):
        traj.move(state, clock.now(), guard, **evidence)

    def cancelled():
        return cancel_at_s is not None and clock.now() >= cancel_at_s

    def timeout(default_s):
        return effective_timeout(default_s, deadline_s, clock.now(), reserve_s)

    def reject(why) -> bool:
        """Charge one error. False if the errors budget is exhausted (episode ended)."""
        slot = ledger.admit({"errors": 1})
        if not slot.ok:
            move(State.BUDGET_EXHAUSTED, "errors", rejected=why)
            return False
        ledger.reconcile(slot.id, {"errors": 1})
        move(State.READY, f"rejected: {why}")
        return True

    def read_back(tool):
        """One postcondition read, or None if it does not fit budget or deadline."""
        wait = timeout(task.tools[tool].timeout_s)
        slot = ledger.admit({"tool_attempts": 1}) if wait > 0 else None
        if slot is None or not slot.ok:
            return None
        seen = task.read_effect(wait)
        ledger.reconcile(slot.id, {"tool_attempts": seen.attempts})
        return seen

    def turn():
        """One turn. Returns the StepView for the detector, or None if the episode ended."""
        nonlocal known
        # 1. model call admission
        request = task.next_request()
        while True:
            q = model_call_reservation(request.input_tokens, request.max_output_tokens, *prices)
            slot = ledger.admit(q)
            if slot.ok:
                break
            smaller = task.compact(request, slot.failing)
            if smaller is None:
                return move(State.BUDGET_EXHAUSTED, ",".join(slot.failing))
            request = smaller
        wait = timeout(model_timeout_s)
        if wait <= 0:
            ledger.reconcile(slot.id, {})
            return move(State.BUDGET_EXHAUSTED, "deadline")
        proposal, used = task.propose(request, wait)
        if cancelled():
            ledger.hold(slot.id)
            return move(State.CANCELLED, "cancelled during model call")
        ledger.reconcile(slot.id, model_call_reservation(request.input_tokens, used, *prices))
        move(State.PROPOSED, "model output received", kind=proposal.kind)
        signature = action_signature(proposal.tool, proposal.args, proposal.kind)
        nothing = StepView(signature, "", *known, t_s=clock.now())

        # 3. proposals that do not dispatch
        if proposal.kind == "abstain":
            return move(State.ABSTAINED, "model abstained")
        if proposal.kind in ("ask", "escalate"):
            return move(State.ESCALATED, f"model asked to {proposal.kind}")
        if proposal.kind == "done":
            return nothing if not finish("done claim checked") else None
        if proposal.kind != "call_tool" or proposal.tool not in task.tools:
            return nothing if reject("malformed proposal") else None
        if proposal.tool not in task.scope:
            return nothing if reject("not authorized") else None
        spec = task.tools[proposal.tool]
        move(State.AUTHORIZED, "schema and scope ok")

        # 4-5. tool admission and dispatch
        slot = ledger.admit(tool_call_reservation(spec.price_uusd, spec.inner_retries))
        if not slot.ok:
            return nothing if reject("budget: " + ",".join(slot.failing)) else None
        wait = timeout(spec.timeout_s)
        if wait <= 0:
            ledger.reconcile(slot.id, {})
            return move(State.BUDGET_EXHAUSTED, "deadline")
        move(State.DISPATCHED, "reservation held", tool=proposal.tool, args=proposal.args, timeout_s=wait)
        obs = task.execute(proposal, wait)
        if cancelled():
            ledger.hold(slot.id)
            if not spec.write:
                return move(State.CANCELLED, "cancelled during tool call")
            move(State.EFFECT_UNKNOWN, "cancelled during write")
            seen = read_back(proposal.tool)
            return move(State.CANCELLED, "cancelled after write", effect=seen.effect if seen else "unknown")
        ledger.reconcile(slot.id, {"tool_attempts": obs.attempts, "cost_uusd": obs.attempts * spec.price_uusd})

        # 6. unknown effect: one read, never a resend
        if spec.write and obs.effect == "unknown":
            move(State.EFFECT_UNKNOWN, "write sent, no response")
            obs = read_back(proposal.tool)
            if cancelled():
                return move(State.CANCELLED, "cancelled after write", effect=obs.effect if obs else "unknown")
            if obs is None or obs.effect not in ("applied", "absent"):
                return move(State.ESCALATED, "effect unknown", effect="unknown")
        move(State.OBSERVED, "result recorded", call_id=obs.call_id, status=obs.status, effect=obs.effect)
        if obs.status != "timeout":
            known = (obs.subgoals, obs.version)
        if finish("goal predicate evaluated"):
            return None
        return StepView(signature, obs.data, *known, call_id=obs.call_id, t_s=obs.t_s)

    def finish(guard) -> bool:
        met = task.verify()
        move(State.VERIFIED, guard, goal_met=met)
        if met:
            move(State.SUCCEEDED, "postcondition observed")
        else:
            move(State.READY, "goal not met")
        return met

    while traj.state not in TERMINAL:
        if cancelled():
            move(State.CANCELLED, "cancelled before dispatch")
            break
        step = turn()
        if step is not None:
            why = detector.observe(step)
            if why:
                move(State.STALLED, why)
    return traj
