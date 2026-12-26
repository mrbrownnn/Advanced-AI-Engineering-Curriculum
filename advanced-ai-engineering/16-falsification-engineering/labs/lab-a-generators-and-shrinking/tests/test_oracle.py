import oracle
from payments import FIXED, Outcome, open_account, run, transfer
from traces import F16_ORIGINAL

H = "HINT: the receiver's ledger and event log are the evidence; the client only has beliefs."


def t(*faults, **kw):
    return (open_account("B"), transfer("i1", "B", 5, faults, **kw))


def test_clean_run_has_no_violation():
    assert oracle.violations(run(t("none", "none"))) == [], H
    assert oracle.signature(run(t("none", "none"))) is None, H


def test_duplicate_is_seen_even_though_client_says_ok():
    out = run(t("ack_lost", "none"))
    assert out.client["i1"] == "OK"
    assert oracle.signature(out) == ("INV-ONE-EFFECT", "ack_lost_after_commit", 2), H


def test_unknown_end_state_and_its_boundary():
    assert oracle.signature(run(t("req_lost", "req_lost"))) == ("INV-TERMINAL-KNOWN", "req_lost_before_receiver", 0), H
    assert oracle.signature(run(t("req_lost", "ack_lost"))) == ("INV-TERMINAL-KNOWN", "ack_lost_after_commit", 1), \
        "HINT: two faults hit one intent; which one crossed the more dangerous boundary?"


def test_boundary_uses_only_attempts_that_were_sent():
    # attempt 1 succeeds, so the fault written for attempt 2 never happens
    out = run(t("none", "ack_lost"))
    assert oracle.violations(out) == [], H
    crash = run(t("crash_mid", "none"), FIXED.__class__(ack_before_commit=True))
    assert oracle.signature(crash) == ("INV-ACKED-IMPLIES-EFFECT", "crash_between", 0), H


def test_effect_after_cancel():
    out = run(t("req_lost", "none", cancel_after=1))
    assert oracle.signature(out) == ("INV-NO-EFFECT-AFTER-CANCEL", "req_lost_before_receiver", 1), \
        "HINT: order matters; compare where the cancel and the commit sit in events."
    # committed before the cancel arrived: not an effect AFTER cancel
    early = run(t("ack_lost", "none", cancel_after=1), FIXED)
    assert "INV-NO-EFFECT-AFTER-CANCEL" not in [s.invariant for s in oracle.violations(early)], H


def test_priority_and_all_intents():
    got = oracle.violations(run(F16_ORIGINAL))
    assert [s.invariant for s in got] == ["INV-ONE-EFFECT", "INV-TERMINAL-KNOWN", "INV-TERMINAL-KNOWN"], \
        "HINT: report every violating intent, most severe invariant first."


def test_harness_error_is_not_a_violation():
    assert oracle.violations(Outcome(harness_error="NO_ACCOUNT", client={"i1": "UNKNOWN"})) == [], \
        "HINT: a case outside the domain cannot falsify the requirement."
