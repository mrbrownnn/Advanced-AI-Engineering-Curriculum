"""Lab A: the reservation ledger (Lesson 12.3, Example B)."""
import json
import pathlib
import sys
import threading

import pytest
from hypothesis import given, settings, strategies as st

from ledger import (BudgetLedger, LedgerError, effective_timeout, model_call_reservation,
                    tool_call_reservation)

EX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "example_b.json").read_text())
KEYS = ("model_calls", "tool_attempts", "cost_uusd")
HINV = "HINT: at every row, does C + R stay at or below B for each resource?"
HREJ = "HINT: a refused action must leave the ledger exactly as it was."
HATOM = "HINT: can two concurrent admissions both read the same R?"


def test_model_reservation_uses_the_output_cap():
    q = model_call_reservation(12_000, 2_000, 3, 15)
    assert q["cost_uusd"] == 66_000, f"row 1 reserves 0.066 USD, got {q}. HINT: the actual output is not known yet."
    assert q["model_calls"] == 1 and q["tokens"] == 14_000, "HINT: tokens = input + output cap."


def test_tool_reservation_covers_inner_retries():
    assert tool_call_reservation(10_000, 2) == {"tool_attempts": 3, "cost_uusd": 30_000}, \
        "HINT: every physical attempt is one unit of the limit, and each one is billed."
    assert tool_call_reservation(10_000, 0) == {"tool_attempts": 1, "cost_uusd": 10_000}, \
        "HINT: with inner retries disabled one call is one attempt."


def test_effective_timeout():
    h = "HINT: min(SDK default, D - now - reserve), and never below zero."
    assert effective_timeout(5, 10, 7, 0.5) == pytest.approx(2.5), h
    assert effective_timeout(5, 10, 1, 0.5) == pytest.approx(5), h
    assert effective_timeout(5, 10, 9.8, 0.5) == 0, h


def test_example_b_replay():
    led = BudgetLedger(EX["limits"])
    tickets = {}
    for s in EX["steps"]:
        if s["op"] in ("model", "search", "write"):
            if s["op"] == "model":
                q = model_call_reservation(s["input"], s["max_output"], 3, 15)
                q.pop("tokens")
            elif s["op"] == "search":
                q = tool_call_reservation(**EX["search"])
            else:
                q = tool_call_reservation(0, 0)
            before = (led.committed, led.reserved)
            a = led.admit(q)
            assert a.ok == s["admit"], f"row {s['row']}: admit={a.ok}. {HINV}"
            if not a.ok:
                assert list(a.failing) == s["failing"], f"row {s['row']}: failing={a.failing}. {HINV}"
                assert (led.committed, led.reserved) == before, f"row {s['row']}. {HREJ}"
            tickets[s["id"]] = a.id
        elif s["op"] == "model_done":
            u = model_call_reservation(s["input"], s["output"], 3, 15)
            u.pop("tokens")
            led.reconcile(tickets[s["id"]], u)
        else:
            led.reconcile(tickets[s["id"]], {"tool_attempts": s["attempts"],
                                             "cost_uusd": s["attempts"] * s["price_uusd"]})
        assert all(led.committed[k] + led.reserved[k] <= EX["limits"][k] for k in KEYS), HINV
        if "after" in s:
            assert [led.committed[k] for k in KEYS] == s["after"], \
                f"after row {s['row']}: C={led.committed}. HINT: commit the actual, refund the rest."
            assert not any(led.reserved.values()), f"after row {s['row']}: R={led.reserved}. HINT: refund q, not u."


def test_admission_at_the_exact_limit():
    led = BudgetLedger({"x": 10})
    assert led.admit({"x": 10}).ok, "HINT: the rule is <=, not <."
    a = led.admit({"x": 1})
    assert not a.ok and a.failing == ("x",), HINV


def test_failing_lists_every_resource():
    a = BudgetLedger({"b": 1, "a": 1, "c": 9}).admit({"b": 2, "a": 2, "c": 2})
    assert a.failing == ("a", "b") and a.id is None, "HINT: the controller needs every reason to pick a cheaper action."


class RendezvousQ(dict):
    """A reservation whose reads wait for the other threads. If admit is atomic the
    others cannot arrive, the wait gives up, and nothing is lost."""

    def __init__(self, data, barrier):
        super().__init__(data)
        self.barrier = barrier

    def _meet(self):
        try:
            self.barrier.wait(timeout=0.02)
        except threading.BrokenBarrierError:
            pass

    def __getitem__(self, k):
        v = super().__getitem__(k)
        self._meet()
        return v

    def items(self):
        for kv in list(super().items()):
            self._meet()
            yield kv


def _race(led, q, n):
    out = []
    ts = [threading.Thread(target=lambda: out.append(led.admit(q).ok)) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def test_concurrent_fan_out_is_atomic():
    for _ in range(3):
        led = BudgetLedger({"tool_attempts": 8})
        ok = _race(led, RendezvousQ({"tool_attempts": 3}, threading.Barrier(3)), 3)
        assert sorted(ok) == [False, True, True] and led.reserved["tool_attempts"] == 6, \
            f"three branches of 3 attempts against 8: admitted {sum(ok)}, R={led.reserved}. {HATOM}"


def test_concurrent_stress():
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(60):
            led = BudgetLedger({"tool_attempts": 8, "cost_uusd": 50})
            ok = _race(led, {"tool_attempts": 3, "cost_uusd": 10}, 6)
            assert sum(ok) == 2 and led.reserved == {"tool_attempts": 6, "cost_uusd": 20}, HATOM
    finally:
        sys.setswitchinterval(old)


def test_cancelled_call_keeps_its_reservation():
    led = BudgetLedger({"cost_uusd": 250_000})
    t = led.admit({"cost_uusd": 90_000}).id
    led.hold(t)
    assert led.reserved["cost_uusd"] == 90_000 and led.held() == {t}, \
        "HINT: the provider may bill tokens already generated. Do not refund before usage is known."
    assert not led.admit({"cost_uusd": 200_000}).ok, HINV
    led.reconcile(t, {"cost_uusd": 40_000})
    assert led.committed["cost_uusd"] == 40_000 and led.reserved["cost_uusd"] == 0 and led.held() == set(), \
        "HINT: a late usage record closes the ticket like any other."


def test_no_usage_record_is_charged_in_full():
    led = BudgetLedger({"cost_uusd": 100})
    t = led.admit({"cost_uusd": 60}).id
    led.hold(t)
    led.charge_in_full(t)
    assert led.committed["cost_uusd"] == 60 and led.reserved["cost_uusd"] == 0, "HINT: assume the worst case."
    with pytest.raises(LedgerError):
        led.reconcile(t, {"cost_uusd": 10})
    assert led.committed["cost_uusd"] == 60, "HINT: a ticket closes once; a second record must not change C."


def test_misuse_raises_and_changes_nothing():
    led = BudgetLedger({"x": 10})
    t = led.admit({"x": 4}).id
    for bad in (lambda: led.reconcile(t, {"x": 5}), lambda: led.reconcile(99, {}), lambda: led.hold(99),
                lambda: led.admit({"unmetered": 1}), lambda: led.admit({"x": -1})):
        with pytest.raises(LedgerError):
            bad()
        assert (led.committed["x"], led.reserved["x"]) == (0, 4), "HINT: validate first, then change state."


def test_views_are_copies():
    led = BudgetLedger({"x": 10})
    led.committed["x"] = -100
    led.reserved["x"] = -100
    assert led.committed == {"x": 0} and led.reserved == {"x": 0}, "HINT: return copies."


@settings(max_examples=120, deadline=None)
@given(limits=st.tuples(st.integers(0, 12), st.integers(0, 12)),
       ops=st.lists(st.tuples(st.sampled_from(["admit", "done", "hold", "full"]), st.integers(0, 6),
                              st.integers(0, 6), st.integers(0, 9)), max_size=40))
def test_property_ledger_matches_open_tickets(limits, ops):
    led = BudgetLedger({"a": limits[0], "b": limits[1]})
    live, spent = {}, {"a": 0, "b": 0}
    for op, x, y, k in ops:
        if op == "admit":
            room = all(led.committed[r] + led.reserved[r] + v <= led.limits[r] for r, v in (("a", x), ("b", y)))
            a = led.admit({"a": x, "b": y})
            assert a.ok == room, HINV
            if a.ok:
                live[a.id] = {"a": x, "b": y}
        elif live:
            t = sorted(live)[k % len(live)]
            if op == "hold":
                led.hold(t)
                continue
            q = live.pop(t)
            u = q if op == "full" else {"a": q["a"] // 2, "b": min(q["b"], 1)}
            led.charge_in_full(t) if op == "full" else led.reconcile(t, u)
            spent = {r: spent[r] + u[r] for r in spent}
        assert led.committed == spent, "HINT: C is the sum of actual charges, nothing else."
        assert led.reserved == {r: sum(q[r] for q in live.values()) for r in spent}, \
            "HINT: R is the sum of the open reservations, nothing else."
