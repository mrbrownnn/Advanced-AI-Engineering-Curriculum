import json
import pathlib

import pytest

import pipeline as pl
import replay as rp

PROBES = [pl.make_request(**p) for p in json.loads(
    (pathlib.Path(__file__).parents[1] / "fixtures" / "probes.json").read_text())]


def manifests(change=None, probes=PROBES):
    return [rp.manifest(pl.run(p, change)) for p in probes]


@pytest.mark.parametrize("change", [None, "noop_key_order", "noop_ids"])
def test_harmless_differences_do_not_alert(change):
    for _ in range(5):
        assert rp.localize(manifests(), manifests(change)) is None, \
            "HINT: which differences appear between two faithful runs?"


@pytest.mark.parametrize("change", ["serializer", "adapter", "dialect", "endpoint", "event_shape", "degraded"])
def test_drift_is_localized_to_the_earliest_boundary(change):
    assert rp.localize(manifests(), manifests(change)) == pl.CHANGES[change][1], "HINT: what is the earliest difference?"


def test_probes_see_only_what_they_exercise():
    assert rp.localize(manifests(), manifests("model")) is None, "HINT: nothing in these probes changes"
    big = [pl.make_request(2000, "EUR", "A")]
    assert rp.localize(manifests(probes=big), manifests("model", big)) == "raw"


def test_manifest_is_privacy_safe():
    rec = pl.run(pl.make_request(31337, "EUR", "ACCT9", memo=4242))
    text = json.dumps(rp.manifest(rec))
    assert not any(s in text for s in ("31337", "ACCT9", "4242", "Transfer")), "HINT: hashes, not content"
    assert set(rp.manifest(rec)["hashes"]) == set(rp.BOUNDARIES)


def test_digest_ignores_order_but_not_values():
    assert rp.digest({"a": 1, "b": [1, 2]}) == rp.digest({"b": [1, 2], "a": 1, "id": "z"})
    assert rp.digest({"b": [1, 2]}) != rp.digest({"b": [2, 1]})
    assert rp.digest({"a": 1}) != rp.digest({"a": "1"})


def test_missing_usage_is_recorded_as_missing():
    assert rp.manifest(pl.run(PROBES[0], "endpoint"))["usage"] is None


def att(tokens, ok):
    return {"tokens": tokens, "accepted": ok}


def test_amplification_worked_examples():
    got = rp.amplification([[att(400, True)], [att(800, False), att(800, False), att(400, True)]])
    assert (got["A"], got["A_tok"], got["wasted_share"]) == pytest.approx((2, 3, 2 / 3))
    roots = [[att(800, True)], [att(800, False), att(600, True)], [att(850, False)] * 4]
    got = rp.amplification(roots)
    assert got["A"] == pytest.approx(7 / 3), "HINT: which requests left the denominator?"
    assert (got["A_tok"], got["zero_accepted"]) == (pytest.approx(4), 1)
    assert rp.amplification([[att(5, False)]])["A_tok"] is None


def test_latency_uses_the_critical_path():
    assert rp.latency_ms(10, [[100], [300, 500], [50]]) == 660


def test_outcome_monitor_window():
    m = rp.OutcomeMonitor(window=4, max_failures=1)
    assert [m.observe(t) for t in ["failed", "accepted", "refused", "accepted", "failed", "failed"]] == \
           [False, False, False, False, False, True]


@pytest.mark.parametrize("boundary,same,expect", [(None, True, "promote"), ("effective", True, "hold"),
    ("raw", True, "hold"), ("normalized", True, "rollback"), ("effective", False, "rollback"),
    (None, False, "rollback")])
def test_canary(boundary, same, expect):
    assert rp.canary_decision(boundary, ["accepted"] if same else ["failed"], ["accepted"]) == expect
