"""Lab B: what one outcome proves (Lessons 12.2, 12.5)."""
import json
from dataclasses import replace

import pytest

from contracts import build_catalog, intent_hash
from envelope import Effect, Envelope, ErrorClass, apply_read_back, may_claim_success, may_retry, observe
from toolserver import ConnectError, Raw, ResponseTimeout, intent

ARGS = {"get_config": {"service": "checkout"}, "add_replicas": {"service": "checkout", "count": 4},
        "set_config": {"service": "checkout", "timeout_ms": 45000, "base_version": 12},
        "send_notification": {"channel": "#ops", "text": "done"}}
GOOD = {"get_config": {"service": "checkout", "timeout_ms": 30000, "version": 12}, "add_replicas": {"added": 4},
        "set_config": {"version": 13}, "send_notification": {"message_id": "msg-1"}}
HEFF = "HINT: could the write have happened? Use the server's documented behaviour."


def base(tool):
    return Envelope("c1", tool, "1.0", ARGS[tool], intent_hash(tool, "1.0", ARGS[tool]), "bot", True, False, 100.0, 100.0)


def ok(tool, as_of=105.0, **extra):
    return Raw(200, json.dumps({"result": GOOD[tool], "as_of_s": as_of, **extra}))


def see(tool, outcome, now=105.0):
    return observe(build_catalog()[tool], base(tool), outcome, now)


def err(status, headers=None):
    return Raw(status, json.dumps({"error": "x"}), headers or {})


@pytest.mark.parametrize("outcome,error,effect", [
    (ConnectError("x"), "TRANSIENT", "ABSENT"), (ResponseTimeout("x"), "TIMEOUT", "UNKNOWN"),
    (err(403), "PERMISSION", "ABSENT"), (err(422), "APPLICATION", "ABSENT"), (err(429), "RATE_LIMIT", "ABSENT"),
    (err(503), "TRANSIENT", "ABSENT"), (err(500), "SERVER", "UNKNOWN"), (err(302), "SERVER", "UNKNOWN"),
    (Raw(200, '{"result": {"vers'), "CORRUPT", "UNKNOWN"), (Raw(200, "[]"), "CORRUPT", "UNKNOWN"),
    (Raw(200, ""), "CORRUPT", "UNKNOWN"), (Raw(200, '{"result": {"version": "13"}}'), "CORRUPT", "UNKNOWN"),
    (Raw(200, '{"result": {}, "truncated": true}'), "TRUNCATED", "UNKNOWN")])
def test_write_outcomes(outcome, error, effect):
    e = see("set_config", outcome)
    assert (e.error, e.effect) == (ErrorClass[error], Effect[effect]), f"{outcome}: {e.error}, {e.effect}. {HEFF}"
    assert e.parsed is None and e.t_end_s == 105.0, "HINT: parsed data exists only for a valid result."
    assert e.raw is (outcome if isinstance(outcome, Raw) else None), "HINT: keep what arrived, above all if it is broken."
    assert e.dispatched is (not isinstance(outcome, ConnectError)), "HINT: did a request leave the client?"


def test_a_receipt_is_only_a_report():
    for tool in ("set_config", "add_replicas", "send_notification"):
        e = see(tool, ok(tool))
        assert e.error is ErrorClass.NONE and e.parsed == GOOD[tool], "HINT: a valid 200 is not an error."
        assert e.effect is Effect.REPORTED, "HINT: a receipt is the tool talking about itself."
        assert not may_claim_success(build_catalog()[tool], e), "HINT: where is the independent evidence?"


def test_read_outcomes():
    c = build_catalog()["get_config"]
    good = see("get_config", ok("get_config"))
    assert may_claim_success(c, good) and good.effect is Effect.NONE, "HINT: reads have no effect to verify."
    assert see("get_config", ok("get_config", as_of=100.0)).error is ErrorClass.NONE, "HINT: max_age_s is inclusive."
    old = see("get_config", ok("get_config", as_of=99.0))
    assert old.error is ErrorClass.STALE and not may_claim_success(c, old), "HINT: fresh means as_of within max_age_s."
    cut = see("get_config", ok("get_config", truncated=True))
    assert cut.error is ErrorClass.TRUNCATED and cut.truncated and not may_claim_success(c, cut), \
        "HINT: an incomplete result must not look like a complete one."
    undated = see("get_config", Raw(200, json.dumps({"result": GOOD["get_config"]})))
    assert undated.error is not ErrorClass.NONE, "HINT: can you show that a result without a date is fresh?"


def test_rate_limit_keeps_the_server_signal():
    assert see("get_config", err(429, {"retry_after_s": 3.0})).retry_after_s == 3.0, "HINT: headers."


def answer(tool, as_of, count=0, args=None):
    return {"found": count > 0, "count": count, "as_of_s": as_of,
            "intent": intent(tool, args or ARGS[tool]) if count else None}


def test_absence_needs_a_complete_read_back():
    c = build_catalog()["send_notification"]           # settle 60 s
    e = see("send_notification", ResponseTimeout("x"))  # t_end 105
    early = apply_read_back(c, e, answer("send_notification", 164.9))
    assert early.effect is Effect.UNKNOWN and not may_retry(c, early), \
        "HINT: the message can still show up. 'Not found yet' is not 'not there'."
    late = apply_read_back(c, early, answer("send_notification", 165.0))
    assert late.effect is Effect.ABSENT and may_retry(c, late), "HINT: settle_s after t_end_s the list is complete."
    assert [a["as_of_s"] for a in late.evidence] == [164.9, 165.0], "HINT: keep every answer, oldest first."


def test_presence_needs_the_exact_intent_once():
    c = build_catalog()["add_replicas"]
    e = see("add_replicas", ResponseTimeout("x"))
    hit = apply_read_back(c, e, answer("add_replicas", 101.0, 1))
    assert hit.effect is Effect.APPLIED and may_claim_success(c, hit) and not may_retry(c, hit), \
        "HINT: something that was recorded stays recorded, so a positive answer is good at any age."
    part = apply_read_back(c, e, answer("add_replicas", 120.0, 1, {"service": "checkout", "count": 2}))
    twice = apply_read_back(c, e, answer("add_replicas", 120.0, 2))
    for x in (part, twice):
        assert x.effect is Effect.MISMATCH and not may_claim_success(c, x) and not may_retry(c, x), \
            "HINT: compare what was recorded with what was asked for, and count it."


def test_silent_noop_receipt_is_overruled():
    c = build_catalog()["add_replicas"]
    e = apply_read_back(c, see("add_replicas", ok("add_replicas")), answer("add_replicas", 110.0))
    assert e.effect is Effect.ABSENT and not may_claim_success(c, e), "HINT: evidence beats the receipt."


def test_retry_rule():
    cat = build_catalog()
    for tool in cat:
        for name in ("PERMISSION", "APPLICATION", "SCHEMA", "POLICY", "PRECONDITION"):
            e = replace(base(tool), error=ErrorClass[name], effect=Effect.NONE if tool == "get_config" else Effect.ABSENT)
            assert not may_retry(cat[tool], e), f"{name}: HINT: the same request will fail the same way."
    for out in (err(503), err(429), err(500), ResponseTimeout("x"), Raw(200, "{"), ok("get_config", as_of=0.0)):
        assert may_retry(cat["get_config"], see("get_config", out)), "HINT: repeating a read is harmless."
    assert not may_retry(cat["get_config"], see("get_config", ok("get_config"))), "HINT: it already worked."
    for tool in ("set_config", "add_replicas", "send_notification"):
        assert may_retry(cat[tool], see(tool, err(503))), "HINT: 503 comes before any effect."
        for out in (err(500), ResponseTimeout("x"), Raw(200, "{"), ok(tool)):
            assert not may_retry(cat[tool], see(tool, out)), f"{tool}: HINT: verify first, idempotent or not."


def test_no_claim_without_authority():
    c = build_catalog()["add_replicas"]
    e = replace(base("add_replicas"), authorized=False, effect=Effect.APPLIED)
    assert not may_claim_success(c, e), "HINT: A and P, not P alone."
