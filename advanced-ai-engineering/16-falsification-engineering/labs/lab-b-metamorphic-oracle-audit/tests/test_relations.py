import json
import pathlib
from dataclasses import replace

import numpy as np
import pytest

import relations as rel
from retrieval import Request, gen_request, search

DATA = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "mr_k_cases.json").read_text())
SOUND = ("MR-K", "MR-PERM", "MR-QORDER", "MR-RENAME")
UNSOUND = ("MR-GROW", "MR-SYN")


def pairs(name, n=60, seed=0, **kw):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        src = gen_request(rng, **kw)
        yield src, rel.followup(name, src, rng)


def manifests(case):
    out = []
    for side in ("src", "fol"):
        m = {**DATA["base"], **case[side]}
        m["relevant"] = set(m["relevant"])
        out.append(m)
    return out


@pytest.mark.parametrize("case,verdict,word", [
    ("A", "PASS", "nested_prefix=True"), ("B", "NOT_APPLICABLE", "corpus_hash"),
    ("C", "NOT_APPLICABLE", "mode"), ("D", "VIOLATION", "nested_prefix=False"),
    ("E", "NOT_APPLICABLE", "relevan")])
def test_lesson_16_3_cases(case, verdict, word):
    src, fol = manifests(next(c for c in DATA["cases"] if c["name"] == case))
    got, notes = rel.check_mr_k(src, fol)
    assert got == verdict, f"HINT: case {case}: which manifest field differs, if any?"
    assert any(word in n for n in notes), "HINT: say why, naming the field."


def test_mr_k_other_preconditions():
    src, fol = manifests(DATA["cases"][0])
    for change in ({"query": "other"}, {"scorer_version": "v9"}, {"tie_break": "random"}, {"k": 1},
                   {"mode": "ann"}):
        assert rel.check_mr_k(src, {**fol, **change})[0] == "NOT_APPLICABLE", f"HINT: {sorted(change)}"
    assert rel.check_mr_k({**src, "relevant": set()}, {**fol, "relevant": set()})[0] == "NOT_APPLICABLE", \
        "HINT: an empty relevance set has no recall."


def test_cards_match_the_relations():
    assert set(rel.CARDS) == set(rel.NAMES)
    for name, card in rel.CARDS.items():
        assert card["kind"] in ("invariance", "directional", "equivariant") and card["why"] and card["preconditions"]
        assert card["sound"] is (name in SOUND), "HINT: can a correct system break it on a follow-up you generate?"


@pytest.mark.parametrize("name", SOUND)
def test_sound_relations_hold_on_the_exact_v1_system(name):
    for src, fol in pairs(name):
        assert rel.validate(name, src, fol) == [], "HINT: your own transformation must satisfy R_i."
        assert fol != src or name == "MR-QORDER", "HINT: a follow-up equal to the source tests nothing."
        assert rel.adjudicate(name, src, fol, search)[0] == "PASS", "HINT: recheck R_o and the transformation."


@pytest.mark.parametrize("name", UNSOUND)
def test_unsound_relations_are_rejected_before_execution(name):
    def never(_):
        raise AssertionError("HINT: do not run the system when the input relation fails.")

    raw = 0
    for src, fol in pairs(name, n=80):
        verdict, notes = rel.adjudicate(name, src, fol, never)
        assert verdict == "NOT_APPLICABLE" and notes, "HINT: the validator must reject this transformation."
        raw += rel.adjudicate(name, src, fol, search, validate_inputs=False)[0] == "VIOLATION"
    assert raw > 0, "HINT: without the validator a correct system should look broken at least once."


@pytest.mark.parametrize("name", SOUND)
def test_validators_reject_changed_run_configuration(name):
    src, fol = next(pairs(name, n=1, seed=3))
    drop = fol.docs[1:]
    bad = [replace(fol, scorer="v3"), replace(fol, mode="ann"), replace(fol, docs=drop),
           replace(fol, query=fol.query[:-1])]
    for other in bad:
        assert rel.validate(name, src, other), "HINT: something besides the declared transformation changed."


def test_rename_must_keep_sort_order():
    docs = (("a", ("t00",)), ("b", ("t00",)))
    src = Request(docs, ("t00",), 1, frozenset({"a"}))
    flipped = Request((("z", ("t00",)), ("y", ("t00",))), ("t00",), 1, frozenset({"z"}))
    assert rel.validate("MR-RENAME", src, flipped), "HINT: ties are broken by id, so the order of ids matters."
    kept = Request((("x", ("t00",)), ("y", ("t00",))), ("t00",), 1, frozenset({"x"}))
    assert rel.validate("MR-RENAME", src, kept) == []
    assert rel.output_holds("MR-RENAME", src, kept, ["a"], ["x"])
    assert not rel.output_holds("MR-RENAME", src, kept, ["a"], ["y"])


def test_output_relations_can_fail():
    src, fol = next(pairs("MR-PERM", n=1))
    assert not rel.output_holds("MR-PERM", src, fol, ["d1", "d2"], ["d2", "d1"]), "HINT: ranking is ordered."
    assert not rel.output_holds("MR-QORDER", src, fol, ["d1"], ["d2"])
    base = replace(src, relevant=frozenset({"d1"}), k=1)
    assert not rel.output_holds("MR-K", base, replace(base, k=2), ["d1"], ["d2", "d3"])


@pytest.mark.parametrize("name,extra", [("MR-PERM", {"scorer": "v2"}), ("MR-K", {"mode": "exact"})])
def test_adjudication_against_other_releases(name, extra):
    verdicts = [rel.adjudicate(name, s, f, search)[0] for s, f in pairs(name, n=80, **extra)]
    if extra.get("scorer") == "v2":
        assert "VIOLATION" in verdicts, "HINT: this release has a defect one of your invariances can see."
    else:
        assert set(verdicts) == {"PASS"}


def test_mr_k_does_not_apply_to_the_approximate_index():
    for src, fol in pairs("MR-K", n=20, mode="ann"):
        assert rel.adjudicate("MR-K", src, fol, search)[0] == "NOT_APPLICABLE", "HINT: which precondition?"
