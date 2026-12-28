import math

import numpy as np
import pytest

from scoring import clustered_se, counts, design_se, lmms, metrics, official, repope, spread, vcd

OUTS = ["I cannot see a dog.", "There is a dog in the image.", "Not visible.", "NO", "Yes."]


def c(tp=0, fp=0, tn=0, fn=0, up=0, un=0):
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, unread_pos=up, unread_neg=un)


def close(got, **want):
    for k, v in want.items():
        assert math.isclose(got[k], v, abs_tol=6e-4), f"{k}: got {got[k]:.4f}. HINT: write down which questions are in the " \
                                                      "numerator and in the denominator under this harness (Lesson 10.3)."


def test_the_lesson_table():
    assert [official(o) for o in OUTS] == ["yes"] * 5, "HINT: official POPE tests exact words with their capitals."
    assert [(vcd(o, "yes"), vcd(o, "no")) for o in OUTS] == [
        ("no", "no"), ("no", "yes"), ("no", "no"), ("no", "no"), ("yes", "yes")], "HINT: substrings, and the label picks the test."
    assert [lmms(o) for o in OUTS] == [None, None, None, "no", "yes"], "HINT: this one abstains unless an answer is stated."
    assert [repope(o) for o in OUTS] == ["no", None, "no", "no", "yes"], "HINT: substrings, in the documented order."


@pytest.mark.parametrize("text,want", [
    ("No, there is none.", "no"), ("There is no dog", "no"), ("It is not there", "no"), ("Yes, no doubt", "no"),
    ("Yes. There is no doubt", "yes"), ("Nothing to see", "yes"), ("no", "no"), ("", "yes"), ("There is no, really", "no")])
def test_official_details(text, want):
    assert official(text) == want, f"{text!r}. HINT: first sentence, commas removed, whole words."


@pytest.mark.parametrize("text,want", [
    (r"so \boxed{ Yes }", "yes"), ("<answer>no</answer>", "no"), ("The answer is no because ...", "no"), ("Answer: YES", "yes"),
    ("I looked twice\nYes!\nthanks", "yes"), ("Yes, there is a dog.", "yes"), ("No. It is a cat.", "no"),
    ("No one is there", None), ("There is no dog", None), ("Notable", None), ("Yesterday, maybe", None),
    ("the answer is nothing", None), ("Yes, but the answer is no", "no"), ("", None)])
def test_lmms_states_or_abstains(text, want):
    assert lmms(text) == want, f"{text!r}. HINT: four patterns, in the given order, whole words, else None."


def test_repope_order():
    assert repope("No, wait, yes") == "yes" and repope("I know it") == "no", "HINT: 'yes' is tested first; 'no' hides in many words."


def test_counts():
    p = ["yes", "no", None, "yes", "no", None, None]
    y = ["yes", "yes", "yes", "no", "no", "no", "no"]
    assert counts(p, y) == c(1, 1, 1, 1, 1, 2), "HINT: unread answers have their own two cells."


def test_five_metrics_on_the_lesson_tables():
    close(metrics(c(1500, 1500)), acc=.5, p=.5, r=1, f1=.6667, yes=1)
    close(metrics(c(1498, 1475, 25, 2)), acc=.5077, p=.5039, r=.9987, f1=.6698, yes=.991)
    close(metrics(c(1350, 300, 1200, 150)), acc=.85, p=.8182, r=.9, f1=.8571, yes=.55)


def test_recall_by_harness():
    x = c(tp=80, fn=5, up=15, fp=20, tn=70, un=10)
    close(metrics(x, "b328f2b"), r=.8, p=.8, acc=.75, yes=.5)
    close(metrics(x, "f95f681"), r=80 / 85, p=.8, acc=.75, yes=.5)
    close(metrics(x, "pre-1592"), r=80 / 85, acc=.75)
    close(metrics(x, "drop"), r=80 / 85, acc=150 / 175, yes=100 / 175)
    r = 80 / 85
    close(metrics(x, "f95f681"), f1=2 * .8 * r / (.8 + r))


def test_yes_ratio_from_labels_cannot_move():
    for x in (c(tp=50, fp=50), c(tn=50, fn=50), c(up=50, un=50), c(tp=30, up=20, tn=10, un=40)):
        close(metrics(x, "pre-1592"), yes=.5)
    close(metrics(c(tp=10, fn=20, tn=10), "pre-1592"), yes=.75)
    close(metrics(c(tn=50, fn=50)), yes=0)


def test_undefined_ratios_are_zero():
    close(metrics(c(tn=5)), p=0, r=0, f1=0, acc=1)
    close(metrics(c(up=5), "drop"), acc=0, yes=0)


def test_design_se():
    assert round(design_se(.87, 3000), 4) == .0061 and round(design_se(.87, 3000, 6, .1), 4) == .0075, \
        "HINT: the variance is inflated by 1 + (k - 1) rho; the standard error by its square root."


def test_clustered_se():
    rng = np.random.default_rng(0)
    x, ids = rng.random(1200) < .8, np.arange(1200)
    assert math.isclose(clustered_se(x, ids), design_se(x.mean(), 1200), rel_tol=.002), \
        "HINT: with one question per image it must equal the simple formula."
    assert math.isclose(clustered_se(np.repeat(x, 6), np.repeat(ids, 6)), clustered_se(x, ids), rel_tol=1e-6), \
        "HINT: six copies of one answer carry no more information than one."
    order = rng.permutation(7200)
    assert math.isclose(clustered_se(np.repeat(x, 6)[order], np.repeat(ids, 6)[order]), clustered_se(x, ids), rel_tol=1e-6), \
        "HINT: questions of one image need not be neighbours in the file."
    assert math.isclose(spread([.2, .9, .4]), .7), "HINT: largest minus smallest."
