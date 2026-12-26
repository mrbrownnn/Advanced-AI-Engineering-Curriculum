import pytest
from five_child import ATTEMPTS, CHILDREN, DEADLINE, MESSAGES
from join import Coordinator, Policy, attempted_work
from sim import Crash, History, Injector

TABLE = [  # README Lesson 14.4
    (Policy("any"), "satisfied", 2, 1, 10),
    (Policy("quorum", 3), "satisfied", 4, 3, 17),
    (Policy("quorum", 4), "satisfied", 8, 4, 25),
    (Policy("all"), "not_satisfied", 10, 4, 27),
    (Policy("partial", 3), "satisfied", 10, 4, 27),
    (Policy("partial", 5), "not_satisfied", 10, 4, 27),
]
IDS = [f"{p.kind}{p.k}" for p, *_ in TABLE]


def run(policy, *crash_at, messages=MESSAGES):
    inj = Injector(*crash_at)
    journal = History(inj=inj)
    replies, i = [], 0
    while True:
        try:  # an unacknowledged message is redelivered to a fresh coordinator
            node = Coordinator(journal, policy)
            node.start(CHILDREN, DEADLINE)
            while i < len(messages):
                replies.append(node.deliver(*messages[i]))
                i += 1
            node.tick(DEADLINE)
            return node, journal, replies, inj
        except Crash:
            pass


@pytest.mark.parametrize("policy,status,at,n,work", TABLE, ids=IDS)
def test_five_child_table(policy, status, at, n, work):
    node, *_ = run(policy)
    view = node.view()
    assert (view.status, view.decided_at, len(view.counted)) == (status, at, n), (
        "HINT: compare with the Lesson 14.4 join table")
    assert attempted_work(ATTEMPTS, view.decided_at) == work
    assert "c4" in view.late, "HINT: a late child is still evidence; keep it"


def test_work_without_cancellation():
    assert attempted_work(ATTEMPTS, 10, cancel_immediate=False) == 29


def test_duplicate_completion_is_not_a_second_child():
    _, _, replies, _ = run(Policy("quorum", 3))
    assert replies[:4] == ["counted", "counted", "duplicate", "counted"]
    node, *_ = run(Policy("quorum", 3), messages=MESSAGES[:3])
    assert node.view().decided_at != 3.5, "HINT: three messages from two children is not a quorum of three"


def test_unknown_child_and_membership_is_fixed():
    node, *_ = run(Policy("all"), messages=MESSAGES[:1])
    node.start(["x"], 99)
    assert node.deliver("x", 1, "completed", 2) == "unknown"


@pytest.mark.parametrize("policy", [p for p, *_ in TABLE], ids=IDS)
def test_crash_at_every_boundary(policy):
    oracle, journal, _, inj = run(policy)
    for i, label in enumerate(inj.trace):
        node, *_ = run(policy, i)
        assert node.view() == oracle.view(), f"HINT: crash at {label} changed the join; rebuild from the journal"


def test_impossible_quorum_fails_early_and_cancel_closes():
    messages = [("c1", 1, "gave_up", 1.0), ("c2", 1, "gave_up", 2.0), ("c3", 1, "gave_up", 3.0)]
    node, *_ = run(Policy("quorum", 3), messages=messages)
    assert (node.view().status, node.view().decided_at) == ("not_satisfied", 3.0)
    node = Coordinator(History(), Policy("all"))
    node.start(CHILDREN, DEADLINE)
    node.cancel(1.0)
    assert node.view().status == "cancelled"
    assert node.deliver("c1", 1, "completed", 2.0) == "late"


def test_completion_after_deadline_is_late_even_before_the_timer_runs():
    node = Coordinator(History(), Policy("any"))
    node.start(CHILDREN, DEADLINE)
    assert node.deliver("c1", 1, "completed", 10.5) == "late"
    assert (node.view().status, node.view().decided_at) == ("not_satisfied", DEADLINE)
