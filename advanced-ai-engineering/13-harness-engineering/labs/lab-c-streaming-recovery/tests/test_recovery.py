import pytest

import recovery as rv
import wire


def check(args):
    if set(args) != {"city"}:
        return "parse_schema"
    return "ok" if args["city"] == "Đà Nẵng" else "semantic"


def run(*scripts, budget=rv.Budget(), policy=rv.Policy(), compatible=True, **kw):
    clock = wire.SimClock()
    targets = [rv.Target(f"t{i}", wire.ScriptedProvider(s, **kw), i == 0 or compatible)
               for i, s in enumerate(scripts)]
    return rv.run_with_recovery(targets, clock, check, budget, policy), clock, targets


@pytest.mark.parametrize("fault,cls", [
    ("auth", "auth"), ("connect_error", "transport"), ("rate_limit", "rate_limit"), ("overload", "overload"),
    ("hang", "deadline"), ("disconnect", "protocol"), ("reorder", "protocol"), ("no_terminal", "protocol"),
    ("length", "truncation"), ("refusal", "refusal"), ("bad_schema", "parse_schema"), ("semantic", "semantic")])
def test_every_fault_has_its_class(fault, cls):
    out, _, _ = run([fault], budget=rv.Budget(max_attempts=1))
    assert (out.status, out.attempts[0].error_class, out.value) == (cls, cls, None), \
        "HINT: no ambiguous response may count as success"


def test_duplicate_delivery_is_harmless():
    assert run(["duplicate"])[0].status == "accepted"


@pytest.mark.parametrize("fault", ["auth", "refusal"])
def test_permanent_outcomes_are_not_retried(fault):
    out, _, t = run([fault, "ok"], ["ok"])
    assert out.status == fault and len(t[0].provider.calls) == 1 and not t[1].provider.calls, \
        "HINT: sending it again unchanged changes nothing"


def test_truncation_needs_a_changed_request():
    out, _, t = run(["length"])
    assert out.status == "accepted" and [c[2] for c in t[0].provider.calls] == [128, 256]


def test_only_compatible_fallback():
    out, _, _ = run(["overload"], ["ok"])
    assert [a.target for a in out.attempts] == ["t0", "t1"] and out.status == "accepted"
    out, _, t = run(["overload"], ["ok"], compatible=False)
    assert out.status == "overload" and not t[1].provider.calls, "HINT: a fallback must be proven compatible"


def test_attempt_budget_and_token_budget():
    out, _, t = run(["bad_schema"])
    assert len(t[0].provider.calls) == 3 == len(out.attempts)
    out, _, t = run(["bad_schema"], budget=rv.Budget(max_attempts=9, max_tokens=200))
    assert len(t[0].provider.calls) == 2


def test_timeouts_come_from_one_deadline():
    assert rv.attempt_timeout(5000, 10_000, 7000) == 3000 and rv.attempt_timeout(5000, 10_000, 12_000) == 0
    out, clock, _ = run(["hang"], budget=rv.Budget(max_attempts=5))
    assert clock.now <= 10_000 and all(a.end_ms <= 10_000 and a.timeout_ms <= 10_000 - a.start_ms
                                       for a in out.attempts), "HINT: a fresh timeout ignores elapsed time"


def test_retry_after_is_honored_inside_the_deadline():
    out, _, t = run(["rate_limit", "ok"], retry_after_ms=3000)
    assert t[0].provider.calls[1][0] >= 3050 and out.status == "accepted"
    out, clock, t = run(["rate_limit"], retry_after_ms=60_000)
    assert clock.now < 10_000 and len(t[0].provider.calls) == 1, "HINT: do not sleep past the deadline"


def test_cancel_stops_everything():
    out, _, t = run(["disconnect", "ok"], cancel_at=300)
    assert out.status == "cancelled" and len(t[0].provider.calls) == 1
    assert out.attempts[0].tokens > 0, "HINT: cancelling the client does not cancel the bill"


def test_slow_consumer_can_exhaust_the_timeout():
    assert run(["ok"], consumer_ms=500, budget=rv.Budget(max_attempts=1))[0].status == "deadline"


@pytest.mark.parametrize("limits,free,root,bounded", [((2, 3, 2), 12, 4, 4), ((3, 3, 3), 27, 3, 3), ((2,), 2, 5, 2)])
def test_nested_retries(limits, free, root, bounded):
    assert rv.layered_dispatches(limits) == free, "HINT: each outer attempt restarts the inner layer"
    ledger = rv.Ledger(root)
    assert rv.layered_dispatches(limits, ledger) == bounded == ledger.used
