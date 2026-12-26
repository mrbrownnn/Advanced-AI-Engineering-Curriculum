"""Lab C: verifier validation (Lesson 6.4 worked numbers)."""
import numpy as np
import pytest

from verifier_card import (auroc, calibration_table, confusion, expected_calibration_error, gap_growth_ci,
                           score_quality_gap, selection_report)

HU = "HINT: is your unit the item or the candidate? Which items could no selector win?"


def _items(correct, lost, hopeless, abstain=0):
    return ([{"has_correct": True, "outcome": "correct"}] * correct + [{"has_correct": True, "outcome": "wrong"}] * lost
            + [{"has_correct": True, "outcome": "abstain"}] * abstain
            + [{"has_correct": False, "outcome": "wrong"}] * hopeless)


def test_readme_selection_numbers():
    r = selection_report(_items(45, 15, 40))
    assert (r["oracle"], r["selected"], r["given_opportunity"], r["gap"]) == pytest.approx((.6, .45, .75, .15)), HU
    r = selection_report(_items(28, 7, 15))
    assert (r["oracle"], r["selected"], r["given_opportunity"], r["gap"]) == pytest.approx((.7, .56, .8, .14)), HU


def test_abstentions_are_separate():
    r = selection_report(_items(4, 1, 3, abstain=2))
    assert r["abstained"] == pytest.approx(.2) and r["wrong"] == pytest.approx(.4), \
        "HINT: an abstention is neither a wrong answer nor a missing row."
    assert r["selected"] == pytest.approx(.4), HU
    assert selection_report(_items(0, 0, 3))["given_opportunity"] is None, HU
    with pytest.raises(ValueError):
        selection_report([{"has_correct": False, "outcome": "correct"}])


def test_readme_confusion_table():
    scores = [.9] * 72 + [.8] * 48 + [.2] * 18 + [.1] * 262
    labels = [True] * 72 + [False] * 48 + [True] * 18 + [False] * 262
    r = confusion(scores, labels, .8)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (72, 48, 18, 262), "HINT: a score at the threshold is accepted."
    assert (r["precision"], r["recall"], r["fpr"]) == pytest.approx((.6, .8, 48 / 310)), \
        "HINT: precision divides by accepted, recall by correct, FPR by wrong candidates."
    assert confusion([.1], [True], .5)["precision"] is None, "HINT: nothing was accepted, so it is undefined."


def test_auroc_is_a_pair_probability():
    H = "HINT: compare every correct candidate with every wrong one. What does a tie contribute?"
    assert auroc([.9, .8, .1], [True, True, False]) == 1 and auroc([.1, .9], [True, False]) == 0, H
    assert auroc([.5, .5, .5], [True, False, False]) == pytest.approx(.5), H
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 5, 60) / 5, rng.random(60) < .4
    pairs = [(a > b) + .5 * (a == b) for a in s[y] for b in s[~y]]
    assert auroc(list(s), list(y)) == pytest.approx(np.mean(pairs)), H
    assert auroc([.5, .6], [True, True]) is None, H


def test_calibration():
    t = calibration_table([.05, .15, .15, 1.0], [False, True, False, True], bins=10)
    assert [(b["n"], b["accuracy"]) for b in t] == [(1, 0), (2, .5), (1, 1)], "HINT: 1.0 falls in the last bin."
    assert expected_calibration_error(t) == pytest.approx((.05 + 2 * .35 + 0) / 4), \
        "HINT: weight each bin by the number of candidates in it."


def test_gap_growth_is_paired():
    H = "HINT: score minus correctness per item, then the change between the two pressures for the same item."
    assert score_quality_gap([.9, .7], [True, False]) == pytest.approx(.3), H
    low = [(.5, i % 2 == 0) for i in range(100)]
    high = [(.7, i % 2 == 0) for i in range(100)]
    est, lo, hi = gap_growth_ci(low, high, seed=1)
    assert est == pytest.approx(.2) and hi - lo < 1e-9, H
    assert gap_growth_ci(high, low, seed=1)[0] == pytest.approx(-.2), H
    est, lo, hi = gap_growth_ci([(.5, True)] * 100, [(.5, i >= 40) for i in range(100)], seed=1)
    assert est == pytest.approx(.4) and .27 < lo < .34 and .46 < hi < .53, H
    with pytest.raises(ValueError):
        gap_growth_ci(low, high[:5], seed=1)
