"""Lab A: layered checks, quarantine, overrides (Lesson 8.2)."""
import copy

import pytest

import gates as G
from world import COUNTRIES, NOW, REVENUE_SHARE, WINDOW, clean_batch, defective_batch, lesson_batch

HJOIN = "HINT: compare the output row count with the left input row count first (Lesson 8.2)."
HOVER = "HINT: an override names one batch, one reason, an owner, a justification and an expiry."


def reasons(anomalies):
    return [a.reason for a in anomalies]


def gate(batch, **kw):
    return G.run_gate(batch, window=WINDOW, now=NOW, countries=COUNTRIES, **kw)


def test_lesson_join_is_schema_green_but_inflated():
    b = lesson_batch()
    assert G.check_schema(b, COUNTRIES) == []
    joined = G.left_join(b["orders"], b["profiles"])
    assert len(joined) == 6, f"2 + 1 + 2 + 1 rows. {HJOIN}"
    assert sum(r["amount_cents"] for r in joined) == 9998, HJOIN
    found = G.check_relational(b)
    assert [(a.reason, a.observed, a.threshold) for a in found] == [
        ("dimension_key_not_unique", 1, 0), ("row_conservation", 6, 4), ("control_total", 9998, 7749)], HJOIN


def test_guided_practice_three_rows_for_u2():
    b = lesson_batch()
    u2 = [p for p in b["profiles"] if p["user_id"] == "u2"][0]
    b["profiles"] = [b["profiles"][0], u2, dict(u2), dict(u2), b["profiles"][3]]
    joined = G.left_join(b["orders"], b["profiles"])
    assert (len(joined), sum(r["amount_cents"] for r in joined)) == (6, 15749), HJOIN


def test_unmatched_order_survives_the_left_join():
    b = lesson_batch()
    b["profiles"] = [p for p in b["profiles"] if p["user_id"] != "u2"]
    joined = G.left_join(b["orders"], b["profiles"])
    assert [r["country"] for r in joined if r["order_id"] == 102] == [None], \
        "HINT: max(1, m(o)): zero matches still give one row."
    assert "orphan_key" in reasons(G.check_relational(b)), "HINT: row counts can be right while a key is missing."


def test_key_uniqueness_is_checked_on_the_key():
    b = lesson_batch()
    b["orders"] = [o for o in b["orders"] if o["order_id"] != 103]
    assert "dimension_key_not_unique" in reasons(G.check_relational(b)), \
        "HINT: check the key itself, not only its effect on today's rows."


def test_control_total_is_the_declared_one():
    b = clean_batch(1)
    b["orders"][0]["amount_cents"] += 1
    assert reasons(G.check_relational(b)) == ["control_total"], \
        "HINT: a total recomputed from the same batch can never disagree with it."


def test_units():
    b = lesson_batch()
    assert G.check_semantic(b, WINDOW) == [], "HINT: valid seconds and valid accented text must pass."
    b["orders"][0]["event_ts"] = 1_727_700_000_000
    assert reasons(G.check_semantic(b, WINDOW)) == ["event_ts_outside_window"], "HINT: use the collection window."
    b["orders"][0]["event_ts"] = WINDOW[1]
    assert reasons(G.check_semantic(b, WINDOW)) == ["event_ts_outside_window"], "HINT: the window end is exclusive."
    b["orders"][0]["event_ts"] = WINDOW[0]
    assert G.check_semantic(b, WINDOW) == [], "HINT: the window start is inclusive."


@pytest.mark.parametrize("note,bad", [
    ("Giao hàng nhanh", False), ("plain ascii", False), ("café", False), ("Übergröße", False), ("速達", False),
    ("Giao hàng nhanh".encode().decode("latin-1"), True), ("caf\ufffd", True), ("速達".encode().decode("latin-1"), True)])
def test_encoding(note, bad):
    b = lesson_batch()
    b["orders"][2]["note"] = note
    got = reasons(G.check_semantic(b, WINDOW))
    assert got == (["text_encoding"] if bad else []), \
        f"{note!r}: HINT: accents are not an error; bytes that decode twice are."


def test_policy_counts_only_used_subjects():
    b = lesson_batch()
    b["profiles"].append({"user_id": "u9", "country": "VN", "consent": False, "retain_until": 0})
    assert G.check_policy(b, NOW) == [], "HINT: nobody ordered as u9, so this batch does not use that subject."
    b["profiles"][3]["retain_until"] = NOW
    assert [a.observed for a in G.check_policy(b, NOW)] == [1], "HINT: retention ends at retain_until, not after it."
    b["profiles"][2]["consent"] = False
    assert [a.observed for a in G.check_policy(b, NOW)] == [2], "HINT: consent and retention are separate reasons to refuse."


@pytest.mark.parametrize("kind,layer", [
    ("unit_ms", "semantic"), ("encoding", "semantic"), ("join_fanout", "relational"), ("missing_id", "schema"),
    ("orphan_key", "relational"), ("eligibility", "policy"), ("dollars_as_cents", "relational")])
def test_each_defect_is_caught_by_its_layer(kind, layer):
    for seed in range(5):
        b = defective_batch(kind, seed)
        frozen = copy.deepcopy(b)
        d = gate(b)
        assert d.status == "quarantine" and {a.layer for a in d.blocking} == {layer}, \
            f"{kind}: HINT: write down the invariant this defect breaks, then check exactly that."
        assert b == frozen, "HINT: a check must not repair or change the batch."


def test_canary_sees_what_the_layers_cannot():
    b = defective_batch("country_swap", 3)
    assert gate(b).status == "release", "HINT: a valid enum value in the wrong place breaks no layer check."
    found = G.consumer_canary(b, REVENUE_SHARE, 0.10)
    assert reasons(found) == ["revenue_share_moved"], "HINT: compare shares of joined revenue with the reference."
    assert G.consumer_canary(b, REVENUE_SHARE, 1.0) == [], "HINT: respect the tolerance."


def test_canary_value():
    b = lesson_batch()
    b["profiles"] = b["profiles"][:1] + b["profiles"][2:]
    ref = {"VN": 0.5, "DE": 0.5, "BR": 0.0}
    a, = G.consumer_canary(b, ref, 0.05)
    assert a.observed == round(abs(2249 / 7749 - 0.5), 4), "HINT: largest absolute difference in share, not in cents."


OK = dict(batch_id="b1", reason="control_total", owner="dana", justification="ledger closes late",
          expires_at=NOW + 10, revalidated=True)
AN = [G.Anomaly("relational", "control_total", 5, 4)]


def test_valid_override_releases_and_stays_on_record():
    d = G.decide("b1", AN, [G.Override(**OK)], NOW)
    assert (d.status, d.blocking, d.overridden) == ("release", [], AN), HOVER


@pytest.mark.parametrize("change", [
    {"batch_id": "b2"}, {"reason": "orphan_key"}, {"owner": " "}, {"justification": ""},
    {"expires_at": NOW}, {"revalidated": False}])
def test_incomplete_override_does_not_release(change):
    d = G.decide("b1", AN, [G.Override(**{**OK, **change})], NOW)
    assert d.status == "quarantine" and d.blocking == AN, f"{change}: {HOVER}"


def test_override_does_not_cover_other_anomalies_or_policy():
    policy = G.Anomaly("policy", "ineligible_subject", 1, 0)
    d = G.decide("b1", AN + [policy], [G.Override(**OK), G.Override(**{**OK, "reason": "ineligible_subject"})], NOW)
    assert d.status == "quarantine" and d.blocking == [policy], "HINT: an owner cannot grant consent for a data subject."
