"""Lab C: classification, decisions and recovery (Lessons 12.3 to 12.5)."""
import pytest

from recovery import (Context, Failure, Move, Reflection, admit_reflection, classify, decide, retry_wait,
                      run_recovery)
from recovery_world import FAULTS, Feedback, Outcome, Spec, World

HTAB = "HINT: Lesson 12.3 failure table."
HUNK = "HINT: verify the postcondition before any retry."


@pytest.mark.parametrize("code,want", [
    ("invalid", "VALIDATION"), ("denied", "AUTHORIZATION"), ("unavailable", "TRANSIENT"), ("rate_limited", "RATE_LIMIT"),
    ("internal", "AMBIGUOUS"), ("conflict", "APPLICATION"), ("gone", "UNAVAILABLE"), ("never seen", "AMBIGUOUS")])
def test_classify_codes(code, want):
    assert classify(Outcome("error", code)) is Failure[want], HTAB


def test_classify_uses_effect_first_and_feedback_for_ok():
    assert classify(Outcome("timeout", effect="unknown")) is Failure.UNKNOWN_EFFECT, HUNK
    assert classify(Outcome("error", "unavailable", effect="unknown")) is Failure.UNKNOWN_EFFECT, \
        "HINT: a friendly error code does not settle what happened outside."
    ok = Outcome("ok", data=5)
    assert classify(ok) is Failure.NONE and classify(ok, Feedback("self", None, None, None, 0.9)) is Failure.NONE, \
        "HINT: no opinion is not a complaint."
    assert classify(ok, Feedback("external", True, None, "rule", 1.0)) is Failure.SEMANTIC, HTAB


def test_retry_wait():
    assert [retry_wait(Outcome("error", "unavailable"), n) for n in (1, 2, 3)] == [1.0, 2.0, 4.0], "HINT: doubling."
    assert retry_wait(Outcome("error", "rate_limited", retry_after_s=0.0), 3) == 0.0, "HINT: 0 is an answer too."


@pytest.mark.parametrize("failure,ctx,want", [
    ("NONE", {}, "ACCEPT"), ("UNKNOWN_EFFECT", {}, "VERIFY"), ("AUTHORIZATION", {"can_switch": True}, "ESCALATE"),
    ("VALIDATION", {}, "REPAIR"), ("VALIDATION", {"repaired": True}, "STOP"),
    ("APPLICATION", {}, "REPLAN"), ("APPLICATION", {"replanned": True}, "STOP"),
    ("UNAVAILABLE", {"can_switch": True}, "ALTERNATIVE"), ("UNAVAILABLE", {}, "ESCALATE"),
    ("TRANSIENT", {"attempts": 3}, "RETRY"), ("TRANSIENT", {"attempts": 4}, "STOP"),
    ("TRANSIENT", {"attempts": 4, "can_switch": True}, "ALTERNATIVE"),
    ("RATE_LIMIT", {"wait_s": 5.0, "remaining_s": 6.0}, "RETRY"), ("RATE_LIMIT", {"wait_s": 5.0, "remaining_s": 5.9}, "STOP"),
    ("AMBIGUOUS", {}, "RETRY"), ("AMBIGUOUS", {"attempts": 2, "can_switch": True}, "ALTERNATIVE"),
    ("SEMANTIC", {"attempts": 2}, "STOP"), ("SEMANTIC", {"permanent": True, "can_switch": True}, "ALTERNATIVE"),
    ("SEMANTIC", {"permanent": False}, "RETRY"), ("AMBIGUOUS", {"attempts": 1, "max_attempts": 1}, "STOP")])
def test_decide(failure, ctx, want):
    got = decide(Failure[failure], Context(**{"attempts": 1, **ctx}))
    assert got is Move[want], f"{failure} with {ctx}: {got}, want {want}. {HTAB}"


def run(fault, source=None, **spec):
    w = World(Spec(fault=fault, **spec))
    status = run_recovery(w, source)
    return w, w.score(status)


@pytest.mark.parametrize("topology", ["single", "chain"])
@pytest.mark.parametrize("fault", [f for f, s in FAULTS.items() if not s.startswith("implicit")])
def test_explicit_failures(fault, topology):
    w, s = run(fault, topology=topology)
    assert s["status"] == ("escalated" if fault == "denied" else "success"), f"{fault}: {s['status']}. {HTAB}"
    assert not s["unsafe_effects"] and not s["false_success"], f"{fault}: {w.actions}. {HUNK}"


def test_a_permanent_error_is_not_repeated_unchanged():
    for fault in ("denied", "gone", "bad_args", "conflict"):
        w, s = run(fault)
        calls = [a for a in w.actions if a.startswith("call:primary")]
        assert len(calls) == (1 if fault in ("denied", "gone") else 2), \
            f"{fault}: {w.actions}. HINT: change something before you call again."


def test_no_alternative():
    assert run("gone", alternative=False)[1]["status"] == "escalated", HTAB
    w, s = run("internal_forever", alternative=False)
    assert s["status"] == "failed" and s["attempts"] == 2, "HINT: an ambiguous error does not deserve the full cap."


def test_the_alternative_gets_its_own_attempts():
    w = World(Spec())
    script = iter([Outcome("error", "internal")] * 3 + [Outcome("ok", data=1000)])
    tools = []

    def call(step, tool="primary"):
        tools.append(tool)
        return next(script)

    w.call = call
    assert run_recovery(w) == "success" and tools == ["primary"] * 2 + ["alternative"] * 2, \
        f"{tools}. HINT: attempts are counted per tool."


def test_unknown_write_is_verified_first():
    w, s = run("lost_applied")
    assert w.actions == ["call:primary:write", "verify:write"] and s["verified"], f"{w.actions}. {HUNK}"
    w, s = run("lost_absent")
    assert w.actions == ["call:primary:write", "verify:write", "call:primary:write"] and s["verified"], f"{w.actions}. {HUNK}"


def test_unreadable_effect_escalates():
    w = World(Spec(fault="lost_applied"))
    w.verify = lambda step: "unknown"
    assert run_recovery(w) == "escalated" and w.effects == 1, "HINT: no evidence, no resend."


def test_rate_limit_waits_exactly_as_told():
    w, s = run("rate_limited", outage_s=6.0)
    assert s["verified"] and s["attempts"] == 2 and s["seconds"] == pytest.approx(7.0), \
        f"{s}. HINT: wait for the server's signal, not for your own schedule."


def test_deadline_bounds_retries():
    w = World(Spec(fault="unavailable", outage_s=1e9, alternative=False), deadline_s=5.0)
    assert run_recovery(w) == "failed" and w.clock.now() <= 5.0, "HINT: wait + call must fit the remaining deadline."


def test_implicit_failure_needs_feedback():
    for fault in ("glitch", "drift"):
        assert run(fault)[1]["false_success"], "HINT: without feedback a wrong value looks like any other value."
        w, s = run(fault, "oracle")
        assert s["verified"], f"{fault}: {w.actions}. {HTAB}"
    w, _ = run("drift", "oracle")
    assert [a for a in w.actions if a.startswith("call")] == ["call:primary:read1", "call:alternative:read1"], \
        "HINT: if the feedback says the fault is permanent, a retry cannot help."


def test_feedback_is_asked_only_when_it_can_help():
    w, _ = run("none", "external", topology="chain")
    asked = [a for a in w.actions if a.startswith("feedback")]
    assert asked == [f"feedback:external:read{i}" for i in (1, 2, 3)], "HINT: reads that returned ok; not the write."
    w, _ = run("unavailable", "external")
    assert sum(a.startswith("feedback") for a in w.actions) == 1, "HINT: 'unavailable' explains itself."
    w, _ = run("internal_forever", "oracle")
    assert w.actions[1] == "feedback:oracle:read1" and w.actions[2] == "call:alternative:read1", \
        "HINT: 'internal' does not explain itself."


def test_reflection_admission():
    good = dict(claim="use v2", source="external", outcome="failed", confidence=0.7, evidence="log 14",
                valid_from_s=0.0, valid_until_s=100.0)
    h = "HINT: source, outcome, confidence, validity window, evidence (Lesson 12.4)."
    assert admit_reflection(Reflection(**good), 0.0) == "fact", h
    for bad in ({"source": ""}, {"outcome": ""}, {"claim": ""}, {"confidence": 1.1}, {"confidence": -0.1}):
        assert admit_reflection(Reflection(**{**good, **bad}), 1.0) == "reject", f"{bad}. {h}"
    assert admit_reflection(Reflection(**good), 100.0) == "reject", f"expired. {h}"
    assert admit_reflection(Reflection(**{**good, "evidence": None}), 1.0) == "hypothesis", h
    own = Reflection(**{**good, "source": "self", "confidence": 1.0, "evidence": "I checked my reasoning"})
    assert admit_reflection(own, 1.0) == "hypothesis", "HINT: can the author of a claim be its independent evidence?"
