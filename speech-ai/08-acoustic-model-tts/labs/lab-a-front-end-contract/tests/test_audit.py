import pathlib
import sys

import pytest
from hypothesis import given, strategies as st

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "starter"))   # frontend.py is provided there
import frontend as fe
from audit import (drift, encode, first_fault, frame_budget, front_end_share, intersperse,
                   inventory_report, rates_by_category)


def test_lesson_numbers():
    assert intersperse([5, 6, 7]) == [0, 5, 0, 6, 0, 7, 0], "HINT: blanks go at both ends too."
    assert len(intersperse(list(range(120)))) == 241 and intersperse([]) == [0], "HINT: 2L+1 holds for L=0."
    assert frame_budget(10, 22050, 256) == 862, "HINT: 861.33 frames of audio do not fit in 861 frames."
    assert frame_budget(256 / 22050, 22050, 256) == 1, "HINT: an exact fit needs no extra frame."


@given(st.lists(st.integers(1, 99), max_size=30), st.integers(100, 105))
def test_intersperse_keeps_symbols_in_order(ids, blank):
    out = intersperse(ids, blank)
    assert out[1::2] == ids and set(out[0::2]) == {blank}, "HINT: which positions hold symbols?"


def test_encode_reports_every_unknown_symbol():
    ids, unknown = encode(["a", "ɾ", "b", "ɾ"], {"a": 0, "b": 4})
    assert ids == [0, 4], "HINT: an id of 0 is a valid id."
    assert unknown == [1, 3], "HINT: return positions, and all of them."


def test_inventory_report_has_two_directions():
    r = inventory_report([["a", ","], ["b", ","]], [["a", "x"], ["x", "b"]])
    assert r["unknown"] == {"x": 2}, "HINT: count the symbols that the model never saw."
    assert r["vanished"] == {",": 2}, "HINT: a model trained with commas also depends on getting them."


def test_drift_finds_what_the_inventory_check_misses():
    words = ["after", "better", "rain", "member"]
    old, new = ({w: fe.g2p_word(w, v) for w in words} for v in ("1.0", "1.1"))
    assert drift(old, new) == ["after", "better", "member"], "HINT: compare the strings, not the symbol sets."
    known = inventory_report(list(old.values()) + [["ə"]], [new["after"], new["member"]])
    assert known["unknown"] == {}, "HINT: these two changed words use only known symbols."
    assert drift({"a": ["x"]}, {"b": ["y"]}) == [], "HINT: only words in both tables can drift."
    assert drift({"a": ["x", "y"]}, {"a": ["y", "x"]}) == ["a"], "HINT: the order of symbols matters too."


def fault(want="a b", got="a b", want_s=("a", " ", "b"), got_s=("a", " ", "b"), unknown=(), heard="a b"):
    return first_fault(want.split(), got.split(), list(want_s), list(got_s), list(unknown), heard.split())


def test_first_fault_blames_the_earliest_stage():
    assert fault() is None, "HINT: a clean sentence has no fault."
    assert fault(got="a c", got_s=("a", " ", "c"), unknown=[2], heard="a c") == "normalization", \
        "HINT: later stages only passed the wrong word on."
    assert fault(got_s=("a", " ", "c"), unknown=[2], heard="a") == "g2p", "HINT: words right, symbols wrong."
    assert fault(unknown=[2], heard="a") == "contract", "HINT: right symbols can still be unknown to the model."
    assert fault(heard="a") == "acoustic", "HINT: nothing before the model was wrong."
    assert fault(got="a c", got_s=("a", " ", "c")) == "normalization", \
        "HINT: a front-end fault exists even when the transcriber happened to write the right word."
    assert fault(got_s=("a", ",", " ", "b")) is None, "HINT: the contract ignores punctuation in this check."


def test_share_and_rates_use_the_right_denominators():
    rec = [dict(category="x", fault="normalization", heard_wrong=True),
           dict(category="x", fault="g2p", heard_wrong=False),
           dict(category="x", fault=None, heard_wrong=False),
           dict(category="y", fault="acoustic", heard_wrong=True)]
    assert front_end_share(rec) == pytest.approx(1 / 2), "HINT: divide by the sentences that were heard wrong."
    assert front_end_share(rec[1:3]) is None, "HINT: no errors means no share, not a share of zero."
    rates = rates_by_category(rec)
    assert rates["x"] == pytest.approx({"normalization": 1 / 3, "g2p": 1 / 3, "contract": 0, "acoustic": 0}), \
        "HINT: x has three sentences, one of them clean."
    assert rates["y"]["acoustic"] == 1


def test_audit_on_known_sentences():
    """The rules normalizer must be caught on forms that need context, and only there."""
    found = {}
    for item in fe.make_corpus(10, seed=3):
        words = fe.words_of(fe.normalize_rules(item))
        found[item.category] = first_fault(fe.words_of(item.spoken), words, [], [], [], words)
    bad = {c for c, f in found.items() if f == "normalization"}
    assert {"year", "phone", "unit", "abbreviation", "fraction", "url"} <= bad, "HINT: compare whole word lists."
    assert not bad & {"currency", "time", "plain"}, "HINT: these forms are handled by the rules."
