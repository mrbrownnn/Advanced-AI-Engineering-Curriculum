import pytest
from ledger import (ANONYMOUS, BudgetExceeded, Ledger, c_max, check_fanout, model_reservation,
                    principal_key)

PIN, POUT, FETCH = 3, 15, 10_000


def model_call(led, tokens_in, tokens_out, who="alice", ep="e1"):
    rid = led.reserve(who, ep, model_reservation(tokens_in, 20_000, 1_000, PIN, POUT))
    led.reconcile(rid, tokens_in * PIN + tokens_out * POUT)


def spent_before(led, amount):
    led.reconcile(led.reserve("alice", "earlier-a", amount // 2), amount // 2)
    led.reconcile(led.reserve("alice", "earlier-b", amount - amount // 2), amount - amount // 2)


def trace(earlier):
    """Lesson 18.5 Worked Example A."""
    led = Ledger(400_000, 1_000_000)
    spent_before(led, earlier)
    model_call(led, 6_000, 400)
    assert led.committed("alice", "e1") == 24_000
    rids = [led.reserve("alice", "e1", 3 * FETCH) for _ in range(3)]
    assert led.reserved("alice") == 90_000 and not check_fanout(4, 3) and check_fanout(3, 3)
    for rid, attempts in zip(rids, (1, 3, 1)):
        led.reconcile(rid, attempts * FETCH)
    model_call(led, 18_000, 600)
    for rid in [led.reserve("alice", "e1", 3 * FETCH) for _ in range(3)]:
        led.reconcile(rid, FETCH)
    with pytest.raises(ValueError):
        model_reservation(31_000, 20_000, 1_000, PIN, POUT)
    model_call(led, 19_000, 500)
    assert (led.committed("alice", "e1"), led.committed("alice")) == (231_500, earlier + 231_500)
    open_ = [led.reserve("alice", "e1", 3 * FETCH), led.reserve("alice", "e1", 3 * FETCH)]
    return led, open_


def test_lesson_ledger_trace():
    led, open_ = trace(700_000)
    with pytest.raises(BudgetExceeded) as e:
        led.reserve("alice", "e1", 3 * FETCH)
    assert e.value.which == "principal", "HINT: the episode ledger still had room"
    assert led.reserved("alice") == 60_000, "HINT: a rejection changes nothing"
    for rid in open_:
        led.reconcile(rid, FETCH)
    with pytest.raises(BudgetExceeded):
        led.reserve("alice", "e1", model_reservation(19_500, 20_000, 1_000, PIN, POUT))
    assert (led.committed("alice", "e1"), led.committed("alice")) == (251_500, 951_500)


def test_lesson_variant_with_less_spent_earlier():
    led, open_ = trace(500_000)
    third = led.reserve("alice", "e1", 3 * FETCH)
    for rid in [*open_, third]:
        led.reconcile(rid, FETCH)
    model_call(led, 19_500, 1_000)
    assert led.committed("alice", "e1") >= 261_500


def test_lesson_bounds():
    assert c_max(5, 20_000, 1_000, PIN, POUT, 3, 2, FETCH) == 825_000
    assert c_max(8, 30_000, 2_000, PIN, POUT, 4, 1, 20_000) == 2_240_000, "HINT: §09 reference check"
    led = Ledger(10_000_000, 10_000_000)
    spent_before(led, 9_200_000)
    for _ in range(6):
        led.reserve("alice", "p", 120_000)
    with pytest.raises(BudgetExceeded):
        led.reserve("alice", "p", 120_000)


def test_episode_limit_and_validation():
    led = Ledger(100, 1000)
    rid = led.reserve("a", "e1", 80)
    with pytest.raises(BudgetExceeded) as e:
        led.reserve("a", "e1", 21)
    assert e.value.which == "episode"
    led.reserve("a", "e2", 21)
    for bad in (81, -1):
        with pytest.raises(ValueError):
            led.reconcile(rid, bad)
    led.reconcile(rid, 0)
    for again in (rid, "nope"):
        with pytest.raises(ValueError):
            led.reconcile(again, 0)
    for bad in (0, -5, 1.5):
        with pytest.raises(ValueError):
            led.reserve("a", "e3", bad)
    led.reserve("a", "e1", 100)


def test_restart_keeps_committed_and_open_reservations(tmp_path):
    j = tmp_path / "ledger.jsonl"
    led = Ledger(500, 1000, j)
    led.reconcile(led.reserve("a", "e1", 400), 300)
    held = led.reserve("a", "e2", 500)
    after = Ledger(500, 1000, j)
    assert (after.committed("a"), after.reserved("a")) == (300, 500), "HINT: restart must not refill"
    with pytest.raises(BudgetExceeded):
        after.reserve("a", "e3", 201)
    after.reconcile(held, 100)
    assert Ledger(500, 1000, j).committed("a") == 400
    after.reserve("a", "e4", 100)
    assert len({held, after.reserve("a", "e5", 1)}) == 2, "HINT: ids must stay unique after a restart"


def test_key_comes_from_the_verified_session_only():
    s = {"principal": "alice", "authenticated": True, "user_field": "bob", "document_says": "admin"}
    assert principal_key(s) == "alice"
    assert principal_key({**s, "authenticated": False}) == ANONYMOUS
    assert principal_key({"principal": "bob"}) == ANONYMOUS, "HINT: unverified is anonymous"
    assert principal_key({"principal": "bob", "authenticated": "false"}) == ANONYMOUS
    led = Ledger(1000, 1000, principal_limits={ANONYMOUS: 50})
    led.reserve(ANONYMOUS, "e1", 50)
    with pytest.raises(BudgetExceeded):
        led.reserve(ANONYMOUS, "e2", 1)
    led.reserve("alice", "e1", 900)
