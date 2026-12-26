import pytest
from approval import ApprovalGate, Decision
from capacity import Shape, estimate, replay_seconds, steps_until_limit
from parties import Executor, signature
from sim import Crash, History, Injector, SimClock


def decision(did="d1", preview="p3", approver="ana", verdict="approve", approval="ap-9", secret=None):
    return Decision(did, approval, preview, verdict, approver,
                    signature(approver, did, approval, preview, verdict, secret))


def setup():
    journal, clock, executor = History(), SimClock(), Executor()
    ApprovalGate(journal, clock, executor).request("ap-9", "p3", "pay", 100)
    return journal, clock, executor, lambda: ApprovalGate(journal, clock, executor)


def test_duplicate_is_accepted_once():
    _, clock, executor, gate = setup()
    clock.advance(40)
    assert gate().decide(decision()) == "accepted"
    clock.advance(1)
    assert gate().decide(decision()) == "duplicate"
    assert gate().run_pending() == ["ap-9"] and gate().run_pending() == []
    assert executor.calls == 1


@pytest.mark.parametrize("at,cancel_at,made,expected", [
    (45, None, decision(preview="p2"), "wrong_version"),
    (70, 60, decision(), "cancelled"),
    (100, None, decision(), "expired"),
    (120, None, decision(), "expired"),
    (10, None, decision(approver="eve"), "unauthorized"),
    (10, None, decision(secret=b"guess"), "unauthenticated"),
    (10, None, decision(approval="ap-0"), "unknown_request"),
])
def test_rejections(at, cancel_at, made, expected):
    journal, clock, executor, gate = setup()
    if cancel_at:
        clock.advance(cancel_at)
        gate().cancel()
    clock.advance(at - clock.now())
    before = len(journal.events)
    assert gate().decide(made) == expected, "HINT: Lesson 14.4 approval table"
    assert gate().run_pending() == [] and executor.calls == 0
    assert len(journal.events) == before + 1, "HINT: rejected decisions belong in the audit trail"


def test_tampered_field_is_unauthenticated():
    _, _, _, gate = setup()
    good = decision(verdict="reject")
    forged = Decision(good.decision_id, good.approval_id, good.preview, "approve", good.approver, good.signature)
    assert gate().decide(forged) == "unauthenticated", "HINT: the signature covers what it authorises"
    assert gate().decide(decision()) == "accepted", "HINT: a forgery must not use up the decision id"


def test_reject_and_supersede():
    _, _, executor, gate = setup()
    assert gate().decide(decision("d1", verdict="reject")) == "accepted"
    assert gate().decide(decision("d2")) == "already_decided"
    gate().request("ap-9", "p4", "pay-more", 100)
    assert gate().decide(decision("d3", preview="p3")) == "wrong_version"
    assert gate().run_pending() == [] and executor.calls == 0
    assert gate().decide(decision("d4", preview="p4")) == "accepted"
    assert gate().run_pending() == ["ap-9"] and list(executor.done.values()) == ["pay-more"]


def test_cancel_after_accept_stops_execution():
    _, _, executor, gate = setup()
    gate().decide(decision())
    gate().cancel()
    assert gate().run_pending() == [] and executor.calls == 0


def test_crash_at_every_boundary_of_decide_and_execute():
    def run(*crash):
        journal, _, executor, gate = setup()
        journal.inj = executor.inj = inj = Injector(*crash)
        answers = []
        while True:
            try:
                answers.append(gate().decide(decision()))
                gate().run_pending()
                return executor, answers, inj
            except Crash:
                pass

    for i, label in enumerate(run()[2].trace):
        executor, answers, _ = run(i)
        assert list(executor.done.values()) == ["pay"], f"HINT: crash at {label}: exactly one effect"
        assert answers[-1] in ("accepted", "duplicate"), f"HINT: resend after crash at {label}"


def test_history_estimates_from_the_lesson():
    embedded = estimate(Shape(40, 2, 1.25, n_sig=10))
    assert (embedded["attempts"], embedded["events"]) == (100, 615)
    assert embedded["kib"] == pytest.approx(794.5)
    assert estimate(Shape(40, 2, 1.25, n_sig=10, p=0.2))["kib"] == pytest.approx(214.5)
    mine = estimate(Shape(120, 3, 1.5))
    assert (mine["events"], mine["kib"]) == (3245, pytest.approx(4213.5)), "HINT: attempts, not activities"
    assert replay_seconds(615, 794.5, 5000, 20) == pytest.approx(0.162, abs=5e-4)


def test_limits():
    shape = Shape(0, 2, 1.25, n_sig=10)
    assert steps_until_limit(shape, 10_240, 10 * 1024) == {"events": 681, "size": 524}
    refs = Shape(0, 2, 1.25, n_sig=10, p=0.2)
    assert steps_until_limit(refs, 10_240, 10 * 1024) == {"events": 681, "size": 2045}
