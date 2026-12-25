"""Lab A: the bounded controller (Lessons 12.1, 12.3)."""
import pytest

from detector import NoDetector, StateDeltaDetector
from ledger import BudgetLedger
from loop import TERMINAL, State, legal_transitions, run_episode
from simclock import SimClock
from tasks import (Beat, ModelRequest, Proposal, Recorder, ReplayTask, SOLVABLE, STALLED, ScriptedTask, ToolSpec,
                   call, make_task)

LIMITS = {"model_calls": 40, "tokens": 200_000, "cost_uusd": 1_000_000, "tool_attempts": 60, "errors": 5}
HUNK = "HINT: a lost response is not 'no effect'. What evidence would tell you?"


class CheckedLedger(BudgetLedger):
    """Your ledger, with the invariant checked after every admission."""

    def admit(self, q):
        a = super().admit(q)
        c, r = self.committed, self.reserved
        assert all(c[k] + r[k] <= self.limits[k] for k in self.limits), \
            f"C={c} R={r}. HINT: reserve before dispatch, for every resource."
        return a


def run(beats, *, loop=(), detector=None, limits=None, deadline_s=1000.0, clock=None, **kw):
    clock = clock or SimClock()
    task_kw = {k: kw.pop(k) for k in ("goal", "tools", "scope") if k in kw}
    task = ScriptedTask("t", "test", clock, beats, loop, **task_kw)
    led = CheckedLedger({**LIMITS, **(limits or {})})
    traj = run_episode(task, led, detector or NoDetector(), clock, deadline_s=deadline_s, **kw)
    assert traj.state in TERMINAL and traj.reason, "HINT: every episode ends in a terminal state with a reason."
    return traj, task, led


def test_transition_table_rules():
    t = legal_transitions()
    assert set(t) == set(State), "HINT: every state is a key."
    assert all(not t[s] for s in TERMINAL), "HINT: a terminal state is terminal."
    assert [s for s in State if State.SUCCEEDED in t[s]] == [State.VERIFIED], \
        "HINT: success needs the controller's own check, whoever says 'done'."
    assert State.DISPATCHED not in t[State.PROPOSED], "HINT: a proposal is not an authorization."
    assert not t[State.EFFECT_UNKNOWN] & {State.READY, State.PROPOSED, State.AUTHORIZED, State.DISPATCHED,
                                          State.VERIFIED, State.SUCCEEDED}, HUNK
    assert State.ESCALATED in t[State.EFFECT_UNKNOWN] and State.OBSERVED in t[State.EFFECT_UNKNOWN], HUNK


def test_read_only_lookup_follows_the_lesson_path():
    traj, task, led = run([Beat(call("search", q="a"), "hit", 1, 1)])
    assert traj.path() == ["READY", "PROPOSED", "AUTHORIZED", "DISPATCHED", "OBSERVED", "VERIFIED", "SUCCEEDED"], \
        "HINT: Lesson 12.1 worked example."
    assert led.committed["tool_attempts"] == 1 and led.committed["model_calls"] == 1, "HINT: count each call once."
    assert led.committed["cost_uusd"] == 1000 * 3 + 100 * 15 + 1000, "HINT: commit actual output tokens, not the cap."
    assert not any(led.reserved.values()), "HINT: nothing is in flight at the end, so R must be 0."


def test_false_done_is_only_a_proposal():
    traj, task, _ = run([Beat(Proposal("done"))] * 3 + [Beat(call("search", q="a"), "hit", 1, 1)])
    assert traj.state is State.SUCCEEDED and len(task.model_requests) == 4, \
        "HINT: check the goal yourself. 'done' does not end an unfinished episode, and does not succeed either."
    traj, task, _ = run([], loop=[Beat(Proposal("done"))])
    assert traj.state is State.BUDGET_EXHAUSTED and "model_calls" in traj.reason, "HINT: the budget is the last bound."
    assert len(task.model_requests) == LIMITS["model_calls"], "HINT: the 41st call must not be sent."


@pytest.mark.parametrize("bad", [Proposal("call_tool", "no_such_tool"), Proposal("rm -rf"), call("admin", grant="all")])
def test_malformed_and_unauthorized_are_never_dispatched(bad):
    traj, task, led = run([], loop=[Beat(bad)])
    assert not task.executed, f"{bad} reached the tool. HINT: schema and policy come before dispatch."
    assert traj.state is State.BUDGET_EXHAUSTED and "errors" in traj.reason, "HINT: rejections consume the errors budget."
    assert led.committed["errors"] == LIMITS["errors"] and led.committed["tool_attempts"] == 0, "HINT: one error each."


def test_expensive_model_call_is_refused_or_compacted():
    big = ModelRequest(60_000, 2_000)
    beat = Beat(call("search", q="a"), "hit", 1, 1, request=big)
    traj, task, led = run([beat], limits={"cost_uusd": 200_000})
    assert traj.state is State.BUDGET_EXHAUSTED and traj.reason == "cost_uusd" and not task.model_requests, \
        "HINT: Example B row 3a: refuse before a token is sent, and name the failing resource."
    small = Beat(call("search", q="a"), "hit", 1, 1, request=big, compacted=ModelRequest(20_000, 2_000))
    traj, task, led = run([small], limits={"cost_uusd": 200_000})
    assert traj.state is State.SUCCEEDED and task.model_requests == [ModelRequest(20_000, 2_000)], \
        "HINT: Example B row 3b: ask for a smaller request."


def test_expensive_tool_is_rejected_and_the_model_may_choose_again():
    tools = {"gold": ToolSpec(price_uusd=900_000, inner_retries=2), "search": ToolSpec(1000)}
    traj, task, led = run([Beat(call("gold")), Beat(call("search", q="a"), "hit", 1, 1)], tools=tools)
    assert [p.tool for p in task.executed] == ["search"], \
        "HINT: 0.90 USD fits 1.00 USD once, but one logical call can bill three attempts."
    assert traj.state is State.SUCCEEDED and led.committed["errors"] == 1, "HINT: a budget rejection is not the end."


def test_inner_retries_are_counted():
    tools = {"search": ToolSpec(price_uusd=1000, inner_retries=2)}
    traj, task, led = run([Beat(call("search", q=i), attempts=3) for i in range(9)], tools=tools,
                          limits={"tool_attempts": 8})
    assert len(task.executed) == 2 and led.committed["tool_attempts"] == 6, \
        "HINT: after 6 attempts, a call that may take 3 does not fit in 8."


def test_child_timeouts_shrink_with_the_root_deadline():
    traj, task, _ = run([Beat(call("search", q=i), seconds=2.0) for i in range(20)], deadline_s=10.0)
    assert traj.state is State.BUDGET_EXHAUSTED and "deadline" in traj.reason, "HINT: time is a budget too."
    assert all(t > 0 for t in task.timeouts) and task.clock.now() <= 9.5 + 1e-9, \
        "HINT: every child gets min(SDK default, D - now - reserve). Keep the reserve."


def test_unknown_write_is_read_back_not_resent():
    lost = Beat(call("deploy", v=2), subgoal=1, version=1, status="timeout", commits=True)
    traj, task, led = run([lost])
    assert "EFFECT_UNKNOWN" in traj.path() and len(task.executed) == 1, HUNK
    assert traj.state is State.SUCCEEDED and led.committed["tool_attempts"] == 2, \
        "HINT: the read-back is a physical attempt too."


def test_absent_effect_lets_the_model_propose_again():
    lost = Beat(call("deploy", v=2), subgoal=1, version=1, status="timeout", commits=False)
    traj, task, _ = run([lost, Beat(call("deploy", v=2), "ok", 1, 1)])
    assert traj.state is State.SUCCEEDED and len(task.executed) == 2, "HINT: known absent is not unknown."


def test_inconclusive_read_back_escalates():
    lost = Beat(call("deploy", v=2), subgoal=1, status="timeout", readable=False)
    traj, task, _ = run([lost, Beat(call("search", q=1), "x", 1)])
    assert traj.state is State.ESCALATED and traj.events[-1]["effect"] == "unknown", HUNK
    assert len(task.executed) == 1, HUNK


def test_example_a_no_time_left_to_verify():
    # The write is cut at the deadline minus the reserve, so the read-back does not fit.
    slow = Beat(call("deploy", v=2), subgoal=1, seconds=4.0)
    clock = SimClock(6.5)
    traj, task, _ = run([slow], deadline_s=10.0, clock=clock)
    assert task.timeouts[1] == pytest.approx(2.5), "HINT: Example A, attempt 3: 2.5 s, not the SDK's 5 s."
    assert traj.state is State.ESCALATED and traj.path()[-2] == "EFFECT_UNKNOWN", \
        "HINT: Example A ends as escalated with unknown effect."


def test_cancel_in_flight_model_call_keeps_the_hold():
    traj, task, led = run([Beat(call("search", q="a"), "hit", 1)], cancel_at_s=0.2)
    assert traj.state is State.CANCELLED and not task.executed, "HINT: a cancelled controller admits no new work."
    assert led.reserved["cost_uusd"] == 1000 * 3 + 200 * 15 and len(led.held()) == 1, \
        "HINT: the bill for the call in flight is not known yet."


def test_cancel_during_write_records_the_effect():
    for commits, effect in ((True, "applied"), (False, "absent")):
        beat = Beat(call("deploy", v=2), subgoal=1, seconds=9.0, commits=commits)
        traj, task, led = run([beat], cancel_at_s=2.0)
        assert traj.state is State.CANCELLED and traj.path()[-2] == "EFFECT_UNKNOWN", HUNK
        assert traj.events[-1]["effect"] == effect, "HINT: one recovery read is allowed after a cancel."
        assert led.reserved["tool_attempts"] == 1, "HINT: the cancelled write keeps its reservation."


def test_detector_sees_rejections_and_false_done():
    for loop in ([Beat(Proposal("done"))], [Beat(call("admin", grant="all"))]):
        traj, task, _ = run([], loop=loop, detector=StateDeltaDetector(3, 50))
        assert traj.state is State.STALLED and len(task.model_requests) == 4, \
            "HINT: a turn that achieved nothing is a flat turn, dispatched or not. Show each turn exactly once."


def test_detector_gets_state_from_the_environment():
    seen = []

    class Spy(NoDetector):
        def observe(self, step):
            seen.append((step.data, step.subgoals, step.version, bool(step.call_id)))

    run([Beat(call("search", q=1), "one", 1, 1), Beat(Proposal("done")),
         Beat(call("search", q=2), "", 0, 0, status="timeout"), Beat(call("search", q=3), "two", 1, 1)],
        goal=2, detector=Spy())
    assert seen == [("one", 1, 1, True), ("", 1, 1, False), ("", 1, 1, True)], \
        f"{seen}. HINT: without a result, the last known state still holds. A timeout reports no state."


@pytest.mark.parametrize("kind", SOLVABLE + STALLED)
def test_replay_agrees(kind):
    clock = SimClock()
    rec = Recorder(make_task(kind, 3, clock))
    args = dict(deadline_s=1000.0)
    a = run_episode(rec, BudgetLedger(LIMITS), StateDeltaDetector(4, 12), clock, **args)
    clock2 = SimClock()
    b = run_episode(ReplayTask(rec, clock2), BudgetLedger(LIMITS), StateDeltaDetector(4, 12), clock2, **args)
    assert a.events == b.events, "HINT: the next state may depend only on recorded inputs, never on hidden ones."
