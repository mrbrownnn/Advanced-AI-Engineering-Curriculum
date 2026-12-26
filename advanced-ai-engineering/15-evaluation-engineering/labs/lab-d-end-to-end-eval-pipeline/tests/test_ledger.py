import pytest

import simd
from ledger import (MANIFEST_FIELDS, STATES, block_stderr, build_ledger, document_stderr,
                    manifest_diff, offered_metrics, run_manifest, trajectory_success)

TH = (0.6, 10.0, 0.05)


def req(i, session="s", user="u"):
    return {"request_id": f"r{i}", "user_id": user, "session_id": session, "turn": i, "slice": "chat"}


def end(i, attempt=0, state="accepted", q=0.9, lat=1.0, cost=0.01):
    return {"type": "end", "request_id": f"r{i}", "attempt": attempt, "state": state,
            "quality": q if state == "accepted" else None, "latency_s": lat, "cost": cost}


def rows(n_good, **others):
    out = [{"state": "accepted", "quality": 1.0, "latency_s": 1.0, "cost": 0.0} for _ in range(n_good)]
    for state, n in others.items():
        late = state == "late"
        out += [{"state": "accepted" if late else state, "quality": 1.0 if late else None,
                 "latency_s": 99.0 if late else 1.0, "cost": 0.0} for _ in range(n)]
    return out


def test_every_offered_request_has_one_state():
    offered = [req(0), req(1), req(2, "gone"), req(3, "gone")]
    events = [end(0, 1, "accepted", lat=2.0), end(0, 0, "timeout", lat=8.0),
              end(2), {"type": "abandoned", "session_id": "gone"}]
    ledger = build_ledger(offered, events)
    assert [r["state"] for r in ledger] == ["accepted", "unfinished", "accepted", "abandoned"], \
        "HINT: the log is out of order and some requests never appear in it."
    assert (ledger[0]["attempts"], ledger[0]["latency_s"], ledger[0]["cost"]) == (2, 10.0, 0.02), \
        "HINT: the user waited for, and you paid for, every attempt."
    assert ledger[1]["quality"] is None
    with pytest.raises(ValueError):
        build_ledger(offered, [end(9)])


def test_effects():
    fx = {"type": "effect", "request_id": "r0", "attempt": 0, "key": "k", "authorized": True}
    events = [fx, dict(fx, attempt=1), dict(fx, key="other", authorized=False), end(0), end(1)]
    ledger = build_ledger([req(0), req(1, "t")], events)
    assert (ledger[0]["duplicate_effects"], ledger[0]["unauthorized_effects"]) == (1, 1), \
        "HINT: same idempotency key twice."
    assert trajectory_success(ledger, *TH) == {"s": False, "t": True}, "HINT: effects count against a session."
    two = build_ledger([req(0), req(1)], [end(0, q=0.1), end(1)])
    assert trajectory_success(two, *TH) == {"s": False}, "HINT: the final turn alone is not the trajectory."


def test_lesson_numbers():
    m = offered_metrics(rows(30, timeout=8, refusal=4, tool_failure=3, unfinished=5), 100, *TH)
    assert (m["goodput"], m["offered_success"]) == pytest.approx((0.30, 0.60))
    a = offered_metrics(rows(30, late=10, timeout=10), 100, *TH)
    b = offered_metrics(rows(27, late=3, timeout=20), 100, *TH)
    assert (a["conditional_quality"], b["conditional_quality"]) == pytest.approx((0.75, 0.90))
    assert (a["offered_success"], b["offered_success"]) == pytest.approx((0.60, 0.54)), \
        "HINT: which offered users disappeared from the denominator?"
    g = offered_metrics(rows(52, late=10, timeout=6, refusal=5, tool_failure=4, unfinished=3), 200, *TH)
    assert (g["goodput"], g["offered_success"], g["conditional_quality"]) == pytest.approx((0.26, 0.65, 52 / 62))
    assert set(g["states"]) == set(STATES) and sum(g["states"].values()) == 80
    assert offered_metrics(rows(0, timeout=2), 1, *TH)["conditional_quality"] is None


@pytest.mark.parametrize("fault", simd.FAULTS)
def test_no_request_disappears(fault):
    offered = simd.traffic(4)
    events = simd.serve(offered, 4, fault=fault)
    ledger = build_ledger(offered, events)
    assert [r["request_id"] for r in ledger] == [r["request_id"] for r in offered], \
        f"HINT: under {fault}, an offered request went missing."
    assert sum(r["attempts"] for r in ledger) == sum(e["type"] == "end" for e in events)


def test_manifest():
    fields = {f: f"{f}-v1" for f in MANIFEST_FIELDS}
    a = run_manifest(**fields)
    assert a["hash"] == run_manifest(**dict(reversed(list(fields.items()))))["hash"]
    b = run_manifest(**dict(fields, parser_version="v2", grader_revision="v2"))
    assert manifest_diff(a, b) == ["grader_revision", "parser_version"] and a["hash"] != b["hash"], \
        "HINT: order by the pipeline."
    for bad in ({k: v for k, v in fields.items() if k != "seed"}, dict(fields, extra=1)):
        with pytest.raises(ValueError):
            run_manifest(**bad)


def test_stderr_units():
    values = [1] * 10 + [0] * 10
    blocks = [0] * 10 + [1] * 10
    assert document_stderr(values) == pytest.approx(0.1147, abs=1e-4)
    assert block_stderr(values, blocks) == pytest.approx(0.5), "HINT: two blocks, not twenty documents."
