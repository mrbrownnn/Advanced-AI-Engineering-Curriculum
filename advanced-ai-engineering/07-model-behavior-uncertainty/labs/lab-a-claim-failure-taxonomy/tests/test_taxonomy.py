import json
import pathlib

import pytest

import taxonomy as tx

FIX = pathlib.Path(__file__).resolve().parents[1] / "fixtures"
CORPUS = json.loads((FIX / "corpus.json").read_text(encoding="utf-8"))
LABELS = json.loads((FIX / "labels.json").read_text(encoding="utf-8"))
EV, ALIASES = CORPUS["evidence"], CORPUS["aliases"]
RESP = {r["id"]: r for r in CORPUS["responses"]}


def rec(value, start="2020-01-01", end=None, authority=1, rid="x"):
    return {"id": rid, "entity": "e", "attribute": "a", "value": value,
            "valid_from": start, "valid_to": end, "authority": authority}


def claim(value, cites=(), attribute="a"):
    return {"id": "c", "entity": "e", "attribute": attribute, "value": value, "cites": list(cites)}


def test_time_decides_the_label():
    ev = [rec("old", end="2026-01-01"), rec("new", start="2026-01-01")]
    for as_of, value, want in [("2025-12-31", "old", "supported"), ("2026-01-01", "old", "stale"),
                               ("2026-01-01", "new", "supported"), ("2025-12-31", "new", "contradicted")]:
        got = tx.label_claim(claim(value), ev, as_of, {})
        assert got == want, f"{value!r} as of {as_of}: got {got}. HINT: valid_to is the first day a record is no longer true."


def test_expired_only_evidence():
    ev = [rec("old", end="2026-01-01")]
    assert tx.label_claim(claim("old"), ev, "2026-06-01", {}) == "stale", "HINT: The evidence once said this. That is not the same failure as an invention."
    assert tx.label_claim(claim("other"), ev, "2026-06-01", {}) == "unsupported", "HINT: With no current record, nothing contradicts the claim."


def test_authority_and_conflict():
    assert tx.label_claim(claim("blog"), [rec("blog"), rec("official", authority=2)], "2026-01-01", {}) == "contradicted", \
        "HINT: A lower-authority record cannot rescue a claim."
    tie = [rec("x", authority=2), rec("y", authority=2), rec("z")]
    for v in "xyz":
        assert tx.label_claim(claim(v), tie, "2026-01-01", {}) == "ambiguous", "HINT: Two equal authorities disagree. The label must go to adjudication."
    # An expired high-authority record must not outrank a current one.
    ev = [rec("old", end="2025-01-01", authority=9), rec("new", start="2025-01-01")]
    assert tx.label_claim(claim("new"), ev, "2026-01-01", {}) == "supported", "HINT: Filter by date first, then by authority."


def test_aliases_are_not_conflicts():
    al = {"ceo": "chief executive"}
    ev = [rec("CEO"), rec("Chief Executive ")]
    assert tx.label_claim(claim("ceo"), ev, "2026-01-01", al) == "supported", "HINT: Two phrasings of one value are not a conflict."


def test_citation_is_a_separate_axis():
    ev = [rec("old", end="2025-01-01", rid="E1"), rec("new", start="2025-01-01", rid="E2")]
    hint = "HINT: Ask what the cited record says, not whether the claim is true."
    assert tx.citation_status(claim("old", ["E1"]), ev, {}) == "ok", hint
    assert tx.citation_status(claim("new", ["E1"]), ev, {}) == "wrong", hint
    assert tx.citation_status(claim("new", ["E1", "E2"]), ev, {}) == "ok", hint
    assert tx.citation_status(claim("new"), ev, {}) == "missing", hint
    assert tx.citation_status(claim("new", ["E2"], attribute="b"), ev, {}) == "wrong", hint


def test_rule_reproduces_the_adjudicated_labels():
    wrong = {}
    for r in RESP.values():
        for c in r["claims"]:
            got = tx.label_claim(c, EV, r["as_of"], ALIASES)
            if got != LABELS["adjudicated"][c["id"]]:
                wrong[c["id"]] = got
    assert not wrong, f"your labels differ on {wrong}. HINT: Print the evidence rows for these claims with fixtures/print_sheet.py."


def score(resp):
    lab = {c["id"]: tx.label_claim(c, EV, resp["as_of"], ALIASES) for c in resp["claims"]}
    cit = {c["id"]: tx.citation_status(c, EV, ALIASES) for c in resp["claims"]}
    return tx.score_response(resp, lab, cit)


def test_lesson_71_mixed_response():
    """Four supported claims, one stale claim, one required omission."""
    facts = [["e", f"a{i}"] for i in range(6)]
    resp = {"id": "r", "claims": [{"id": str(i), "entity": "e", "attribute": f"a{i}"} for i in range(5)],
            "required": facts, "answerable": True, "refused": False, "citations_required": True}
    labels = {str(i): "supported" for i in range(4)} | {"4": "stale"}
    s = tx.score_response(resp, labels, {str(i): "ok" for i in range(5)})
    hint = "HINT: Precision divides by claims made. Recall divides by facts owed."
    assert s["precision"] == pytest.approx(4 / 5), hint
    assert s["recall"] == pytest.approx(4 / 6), hint
    assert s["causes"] == ["omission", "stale"], "HINT: One bad response, two different fixes."
    assert s["fail"] is True and s["severity"] == tx.SEVERITY["stale"] + tx.SEVERITY["omission"], "HINT: Sum the declared weight of each distinct cause."


def test_refusals_and_uncited_claims():
    ok = score(RESP["R08"])
    assert ok["causes"] == [] and ok["precision"] is None and ok["recall"] is None, \
        "HINT: Refusing an unanswerable prompt is correct, and precision over zero claims is undefined."
    assert score(RESP["R10"])["causes"] == ["invalid_refusal"], "HINT: One refusal is one failure. Do not count its omissions again."
    assert score(RESP["R10"])["recall"] == 0, "HINT: The fact was owed and not delivered."
    assert score(RESP["R13"])["causes"] == ["missing_citation"], "HINT: True and uncited breaks this contract only because citations are required."
    assert score(RESP["R07"])["causes"] == [], "HINT: The same uncited style is fine when the contract does not ask for citations."


def test_omission_needs_silence():
    s = score(RESP["R12"])
    assert s["causes"] == ["omission", "stale"] and s["recall"] == 0, "HINT: A stale claim about a required fact is not an omission; a missing one is."
    assert score(RESP["R01"])["causes"] == ["stale"], "HINT: The hours were addressed, with an old value."


def test_ambiguous_claims_leave_the_denominator():
    s = score(RESP["R06"])
    assert s["precision"] is None and not s["fail"], "HINT: An undecidable claim is not a failure and not a success."
    assert score(RESP["R05"])["precision"] == pytest.approx(1 / 3), "HINT: R05 has four claims, one of them undecidable."


def test_kappa():
    a = ["s"] * 45 + ["f"] * 5 + ["s"] * 5 + ["f"] * 45
    b = ["s"] * 50 + ["f"] * 50
    assert tx.cohen_kappa(a, b) == pytest.approx(0.8), "HINT: Here chance agreement is 0.5."
    # 90% raw agreement, no better than luck.
    a = ["s"] * 95 + ["f"] * 5
    b = ["s"] * 90 + ["f"] * 5 + ["s"] * 5
    assert tx.cohen_kappa(a, b) < 0, "HINT: Use each rater's own label frequencies for chance agreement."
    assert tx.cohen_kappa(["s"] * 4, ["s"] * 4) is None, "HINT: With one label in use, kappa is 0/0."


def test_evaluator_errors():
    gold = {"1": "stale", "2": "stale", "3": "contradicted", "4": "supported", "5": "ambiguous", "6": "supported"}
    auto = {"1": "supported", "2": "contradicted", "3": "stale", "4": "stale", "5": "supported", "6": "supported"}
    e = tx.evaluator_errors(auto, gold)
    hint = "HINT: A miss is a failure that the judge passes. Naming the wrong failure type is not a miss."
    assert e["missed"] == ["1"] and e["false_alarm"] == ["4"], hint
    assert e["miss_rate_by_label"] == {"stale": 0.5, "contradicted": 0.0}, hint


def test_hidden_by_response_label():
    def s(causes, precision=0.5):
        return {"causes": causes, "fail": bool(causes), "precision": precision}
    rows = [s(["stale"]), s(["omission", "stale"]), s(["missing_citation", "wrong_citation"], 1.0),
            s(["unsupported"], None), s([], 1.0)]
    out = tx.hidden_by_response_label(rows)
    assert out["failing"] == 4, "HINT: Only failing responses are in the denominator."
    assert out["mixed_share"] == pytest.approx(1 / 4), "HINT: Both citation causes share one intervention."
    assert out["partly_right_share"] == pytest.approx(3 / 4), "HINT: Precision None is not partly right."
    assert tx.hidden_by_response_label([s([], 1.0)])["mixed_share"] is None, "HINT: A share of zero failures is undefined."
