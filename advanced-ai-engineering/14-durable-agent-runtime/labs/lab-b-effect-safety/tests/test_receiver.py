import pytest
from receiver import AtomicReceiver, CheckThenActReceiver, Request, intent_hash
from recovery import recover
from sim import Crash, History, Injector, SimClock, TxStore, all_schedules, drive

REQ = Request("tenant-1/charge", "wf-42/charge/1", "A", 30)


def build(kind=AtomicReceiver, *crash_at, **kw):
    store = TxStore()
    receiver = kind(store, SimClock(), **kw)
    store.inj = Injector(*crash_at)
    return receiver


def race(kind, n=2):
    def make():
        receiver = build(kind)
        return [receiver.deliver(REQ) for _ in range(n)], receiver
    return list(all_schedules(make))


def test_canonical_hash_ignores_key_order():
    assert intent_hash({"account": "A", "amount": 30}) == intent_hash({"amount": 30, "account": "A"})
    assert intent_hash({"account": "A", "amount": 30}) != intent_hash({"account": "A", "amount": 50})


@pytest.mark.parametrize("kind", [AtomicReceiver, CheckThenActReceiver])
def test_one_at_a_time_replay_and_conflict(kind):
    receiver = build(kind)
    first, again = drive(receiver.deliver(REQ)), drive(receiver.deliver(REQ))
    other = drive(receiver.deliver(Request(REQ.scope, REQ.key, "A", 50)))
    assert (first.status, again.status, again.receipt) == ("APPLIED", "REPLAYED", first.receipt)
    assert other.status == "KEY_CONFLICT", "HINT: a reused key with another intent is not a replay"
    assert receiver.balance() == 70


def test_new_key_or_new_scope_is_a_new_effect():
    receiver = build()
    drive(receiver.deliver(REQ))
    assert drive(receiver.deliver(Request(REQ.scope, "k10", "A", 30))).status == "APPLIED"
    assert drive(receiver.deliver(Request("tenant-2/charge", REQ.key, "A", 30))).status == "APPLIED"
    assert receiver.balance() == 10


def test_epoch_fencing_accepts_equal_and_rejects_older():
    receiver = build(balance=1000)
    statuses = [drive(receiver.deliver(Request("s", f"k{i}", "A", 1, epoch=e))).status
                for i, e in enumerate([12, 11, 12, 13, 12])]
    assert statuses == ["APPLIED", "STALE_EPOCH", "APPLIED", "APPLIED", "STALE_EPOCH"], (
        "HINT: Lesson 14.3 Guided Practice (a)")


def test_at_most_one_store_access_per_step():
    for kind in (AtomicReceiver, CheckThenActReceiver):
        receiver = build(kind)
        gen = receiver.deliver(REQ)
        while True:
            before = receiver.store.accesses
            try:
                next(gen)
            except StopIteration:
                break
            finally:
                assert receiver.store.accesses - before <= 1, "HINT: yield before every store access"


@pytest.mark.parametrize("n", [2, 3])
def test_atomic_receiver_survives_every_interleaving(n):
    for schedule, responses, receiver in race(AtomicReceiver, n):
        assert receiver.balance() == 70, f"HINT: duplicate effect in schedule {schedule}"
        assert sorted(r.status for r in responses) == ["APPLIED"] + ["REPLAYED"] * (n - 1)


def test_check_then_act_loses_an_alternating_interleaving():
    receiver = build(CheckThenActReceiver)
    live = [receiver.deliver(REQ), receiver.deliver(REQ)]
    while live:  # one step each, in turn
        for gen in list(live):
            try:
                next(gen)
            except StopIteration:
                live.remove(gen)
    assert receiver.balance() == 40, "HINT: build the naive version faithfully; where is its gap?"


def test_atomic_receiver_survives_every_crash_point():
    probe = build()
    drive(probe.deliver(REQ))
    for i, label in enumerate(probe.store.inj.trace):
        receiver = build(AtomicReceiver, i)
        with pytest.raises(Crash):
            drive(receiver.deliver(REQ))
        retry = drive(receiver.deliver(REQ))
        assert receiver.balance() == 70, f"HINT: crash at {label} then retry left a wrong balance"
        assert retry.receipt == "r-1"


def history_with_intent():
    history = History()
    history.append("Started", input={})
    history.append("ActivityScheduled", key=REQ.key, hash=intent_hash(REQ.intent))
    return history


def test_recovery_crash_sweep_converges():
    def run(crash=None):
        inj = Injector() if crash is None else Injector(crash)
        receiver, history = build(), history_with_intent()
        receiver.store.inj = history.inj = inj
        try:
            recover(history, receiver, REQ)
        except Crash:
            pass
        recover(history, receiver, REQ)
        return receiver, history, inj

    for i, label in enumerate(run()[2].trace):
        receiver, history, _ = run(i)
        done = [e for e in history.events if e["type"] == "ActivityCompleted"]
        assert receiver.balance() == 70 and len(done) == 1 and done[0]["receipt"] == "r-1", (
            f"HINT: crash at {label}: one effect, one completion")


def test_w3_commit_without_ack_is_reconciled():
    receiver, history = build(), history_with_intent()
    drive(receiver.deliver(REQ))
    assert recover(history, receiver, REQ) == ("reconciled", "r-1")
    assert recover(history, receiver, REQ) == ("from_history", "r-1")
    assert receiver.balance() == 70


def test_w1_nothing_known_is_dispatched():
    receiver, history = build(), history_with_intent()
    assert recover(history, receiver, REQ) == ("dispatched", "r-1")


def test_r1_retention_expiry():
    receiver, history = build(retention_s=60), history_with_intent()
    drive(receiver.deliver(REQ))
    receiver.clock.advance(60)
    assert receiver.purge() == 0, "HINT: purge records OLDER than the window"
    receiver.clock.advance(1)
    assert receiver.purge() == 1
    assert recover(history, receiver, REQ) == ("reconciled", "r-1"), "HINT: which record did not expire?"
    assert receiver.balance() == 70
    assert drive(receiver.deliver(REQ)).status == "APPLIED" and receiver.balance() == 40, (
        "HINT: a blind retry after purge is the case the key cannot protect")


def test_conflicting_evidence_escalates():
    receiver, history = build(), history_with_intent()
    drive(receiver.deliver(Request(REQ.scope, REQ.key, "A", 50)))
    assert recover(history, receiver, REQ) == ("escalate", None)
    assert receiver.balance() == 50 and len(history.events) == 2


def test_stale_worker_recovery_escalates():
    receiver, history = build(), history_with_intent()
    drive(receiver.deliver(Request(REQ.scope, "other", "A", 1, epoch=8)))
    stale = Request(REQ.scope, REQ.key, "A", 30, epoch=7)
    assert recover(history, receiver, stale) == ("escalate", None)
    assert receiver.balance() == 99
