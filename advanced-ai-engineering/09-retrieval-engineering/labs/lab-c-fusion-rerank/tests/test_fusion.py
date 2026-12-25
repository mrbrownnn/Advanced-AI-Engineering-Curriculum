"""Lab C: fusion against the Lesson 9.4 numbers, plus invariants."""
import json
import pathlib

import pytest
from hypothesis import given, settings, strategies as st

from fusion import normalize_identity, rrf, union_recall

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson94_95.json").read_text())
LEX, DEN = FIX["lexical"], FIX["dense"]
HR = "HINT: write out w / (c + rank) for each branch with ranks starting at 1; a missing id adds 0."
HID = "HINT: chunk ids of one article split its votes. Collapse them inside each branch, then rank."


def test_lesson94_c60():
    got = rrf([LEX, DEN])
    assert [d for d, _ in got] == ["d2", "d1", "d3", "d5", "d7", "d8", "d9"], HR
    s = dict(got)
    assert (s["d2"], s["d1"], s["d3"], s["d9"]) == pytest.approx((0.032018, 0.032002, 0.031778, 0.015385), abs=1e-6), HR


def test_lesson94_c1_and_weights():
    got = rrf([LEX, DEN], c=1)
    assert [d for d, _ in got[:3]] == ["d2", "d3", "d1"], f"c decides d1 against d3. {HR}"
    assert [s for _, s in got[:3]] == pytest.approx([0.7, 0.6667, 0.5833], abs=1e-4), HR
    w = rrf([LEX, DEN], weights=[2, 1])
    assert [d for d, _ in w[:3]] == ["d3", "d1", "d2"], f"Guided practice (a). {HR}"
    assert w[0][1] == pytest.approx(0.048172, abs=1e-6), HR


def test_ties_and_bad_input():
    assert [d for d, _ in rrf([["b"], ["a"]])] == ["a", "b"], "HINT: equal scores, ascending id."
    with pytest.raises(ValueError):
        rrf([["a", "b", "a"]])
    with pytest.raises(ValueError):
        rrf([LEX, DEN], weights=[1])


ranking = st.lists(st.sampled_from("abcdefgh"), unique=True, max_size=8)


@settings(max_examples=80, deadline=None)
@given(ranking, ranking)
def test_fusion_neither_loses_nor_invents(a, b):
    got = [d for d, _ in rrf([a, b])]
    assert set(got) == set(a) | set(b) and len(got) == len(set(got)), \
        "HINT: fusion returns exactly the union. It cannot recover what no branch found."
    assert [d for d, _ in rrf([a, b], weights=[1, 0]) if d in a] == a, "HINT: with weight 0 a branch has no say."


def test_identity_normalization():
    assert normalize_identity(["a#0", "b#0", "a#1", "c#0"], {"a#0": "a", "a#1": "a", "b#0": "b", "c#0": "c"}) \
        == ["a", "b", "c"], HID
    assert normalize_identity(["x", "y"], {}) == ["x", "y"], "HINT: an id without a parent is its own identity."


def test_fragmented_votes_change_the_winner():
    parent = {"a#0": "a", "a#1": "a", "b": "b"}
    lex, den = ["a#0", "b"], ["a#1", "b"]
    assert rrf([lex, den])[0][0] == "b", "HINT: raw ids give a#0 and a#1 one vote each, b gets two."
    fused = rrf([normalize_identity(r, parent) for r in (lex, den)])
    assert fused[0][0] == "a", HID


def test_union_recall():
    assert union_recall([LEX, DEN], {"d4", "d6"}, 5) == 0.0, "HINT: no fusion setting can find d4 or d6."
    assert union_recall([LEX, DEN], {"d9", "d5", "d4"}, 5) == pytest.approx(2 / 3), "HINT: found by any branch counts."
    assert union_recall([LEX, DEN], {"d9", "d5"}, 2) == 0.5, "HINT: apply the depth to each branch."
    assert union_recall([LEX, DEN], {"d1"}, 5) == 1.0, "HINT: found twice is still found once."
    assert union_recall([LEX], set(), 5) is None, "HINT: nothing relevant, nothing to recall."
