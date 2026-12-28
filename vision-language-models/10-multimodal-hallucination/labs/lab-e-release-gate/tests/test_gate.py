import math

import numpy as np
import pytest

from gate import explained_by_length, gate, image_effect, relative_reduction, verdict


def width(e):
    return e[1][1] - e[1][0]


def test_effect_is_paired_and_signed():
    v, (lo, hi) = image_effect([0, 1, 0, 1], [1, 1, 1, 1], [0, 0, 1, 1])
    assert v == .5 and lo == hi == .5, "HINT: tuned minus base, item by item. Both images change by the same amount."
    rng = np.random.default_rng(0)
    hard = rng.random(600) < .5
    v, ci = image_effect(hard, hard, np.arange(600))
    assert v == 0 and ci == (0, 0), "HINT: identical answers have no uncertainty in their difference. Pair before you resample."


def test_images_are_the_unit():
    rng = np.random.default_rng(1)
    base, tuned, ids = rng.random(200) < .6, rng.random(200) < .7, np.arange(200)
    one = image_effect(base, tuned, ids)
    six = image_effect(np.repeat(base, 6), np.repeat(tuned, 6), np.repeat(ids, 6))
    assert math.isclose(one[0], six[0]) and .8 < width(six) / width(one) < 1.25, \
        "HINT: six copies of each answer must not shrink the interval."
    p = rng.permutation(1200)
    mixed = image_effect(np.repeat(base, 6)[p], np.repeat(tuned, 6)[p], np.repeat(ids, 6)[p])
    assert .8 < width(mixed) / width(one) < 1.25, "HINT: items of an image need not be neighbours."
    se = (tuned.astype(float) - base).std() / math.sqrt(200)
    assert .8 < width(one) / (2 * 1.96 * se) < 1.2, "HINT: a 95% interval, from the 2.5% to the 97.5% point."


def test_unequal_images():
    ids = [0] * 9 + [1]
    v, (lo, hi) = image_effect([0] * 10, [1] * 9 + [0], ids)
    assert math.isclose(v, .9) and lo == 0 and hi == 1, "HINT: weight by items: total change over total items in every draw."
    assert image_effect([0] * 10, [1] * 9 + [0], [f"img{i}" for i in ids]) == (v, (lo, hi)), "HINT: ids are names, not numbers."
    many = np.repeat(np.arange(100), [9, 1] * 50)                      # images with 9 items change, the others do not
    v, (lo, hi) = image_effect(np.zeros(500), many % 2 == 0, many)
    assert math.isclose(v, .9) and .8 < lo < .9 < hi < 1, "HINT: the draws must weight items as the value does."
    with pytest.raises(ValueError):
        image_effect([0, 1], [1], [0, 1])


def test_reductions():
    assert math.isclose(relative_reduction(.4, .0772), .807), "HINT: Lesson 10.7: 80.7% of an illustrative 0.40."
    assert relative_reduction(.1, .2) == -1 and relative_reduction(0, .1) is None, "HINT: an increase is a negative reduction."
    assert math.isclose(explained_by_length(-.2, -.05), .75), "HINT: 0.05 of 0.20 is left at matched length."
    assert explained_by_length(-.2, -.2) == 0 and explained_by_length(-.2, 0) == 1 and explained_by_length(0, .1) is None, \
        "HINT: nothing explained is 0, everything explained is 1."
    assert math.isclose(explained_by_length(-.1, .05), 1.5), "HINT: above 1 means that the sign turned at matched length."


@pytest.mark.parametrize("ci,side,limit,want", [
    ((.01, .05), "above", 0, "pass"), ((-.01, .05), "above", 0, "unclear"), ((-.05, -.01), "above", 0, "fail"),
    ((-.05, 0), "above", 0, "fail"), ((0, .05), "above", 0, "unclear"), ((-.03, .01), "above", -.05, "pass"),
    ((-.05, -.01), "below", 0, "pass"), ((-.05, .01), "below", 0, "unclear"), ((0, .02), "below", 0, "fail"),
    ((.01, .02), "below", .05, "pass")])
def test_verdict(ci, side, limit, want):
    assert verdict((sum(ci) / 2, ci), side, limit) == want, "HINT: look at both ends of the interval, not at the value."


def test_verdict_edges():
    assert verdict(None, "above", 0) == "missing", "HINT: not measured is its own state."
    with pytest.raises(ValueError):
        verdict((0, (0, 0)), "over", 0)


def test_gate():
    rules = {"chair": ("below", 0), "pope": ("above", -.01), "text": ("above", -.02)}
    good = {"chair": (-.1, (-.15, -.05)), "pope": (.0, (-.005, .005)), "text": (0, (-.01, .01))}
    assert gate(good, rules) == {"verdicts": dict.fromkeys(rules, "pass"), "ship": True, "blocking": []}, "HINT: all pass, ship."
    g = gate({"chair": (-.1, (-.15, .01)), "pope": (-.1, (-.2, -.05))}, rules)
    assert not g["ship"] and g["blocking"] == ["chair", "pope", "text"], "HINT: unclear, fail and missing all block."
    assert g["verdicts"] == {"chair": "unclear", "pope": "fail", "text": "missing"}, "HINT: say why each rule blocks."
    assert not gate({}, {})["ship"], "HINT: an empty gate is no permission."
    with pytest.raises(ValueError):
        gate({**good, "blind": (0, (0, 0))}, rules)
