import itertools

import numpy as np
import pytest
import torch

from probes import (choice_accuracy, count_captions, false_caption, full_caption, negation_captions, swap_loss,
                    wilson, winoground)
from toy_world import COLOUR_NAMES, RELATIONS, SHAPES, Obj, tokenize

A, B = Obj("circle", "red", 0, 0, 1), Obj("square", "blue", 0, 0, 1)
TRUE = "a red circle above a blue square"


def rng(seed=0):
    return np.random.default_rng(seed)


def test_full_caption():
    assert full_caption(A, B, "above") == TRUE and full_caption(B, A, "left of") == "a blue square left of a red circle"


def test_swaps_keep_the_bag_of_words():
    got = {k: false_caption(k, A, B, "above", rng()) for k in ("swap_order", "swap_attribute")}
    assert got["swap_order"] == "a blue square above a red circle", "HINT: only the two phrases move."
    assert got["swap_attribute"] == "a blue circle above a red square", "HINT: only the two colours move."
    for t in got.values():
        assert sorted(t.split()) == sorted(TRUE.split()), "HINT: a swap probe has the same words. That is its point."
    assert false_caption("replace_relation", A, B, "above", rng()) == "a red circle below a blue square"


def test_swap_order_is_false_not_a_paraphrase():
    assert false_caption("swap_order", A, B, "left of", rng()) != f"a blue square {RELATIONS['left of']} a red circle", \
        "HINT: if you also flip the relation word, the caption is true again."


def test_replacements_are_never_in_the_scene():
    objects, colours = set(), set()
    for i in range(300):
        w = false_caption("replace_object", A, B, "above", rng(i)).split()
        assert w[:2] + w[3:] == TRUE.split()[:2] + TRUE.split()[3:], "HINT: change exactly one word."
        objects.add(w[2])
        w = false_caption("replace_attribute", A, B, "above", rng(i)).split()
        assert w[:1] + w[2:] == TRUE.split()[:1] + TRUE.split()[2:], "HINT: change exactly one word."
        colours.add(w[1])
    assert objects == set(SHAPES) - {"circle", "square"}, "HINT: use all shapes that are absent, and only those."
    assert colours == set(COLOUR_NAMES) - {"red", "blue"}, "HINT: use all colours that are absent, and only those."


def test_added_object_is_absent():
    for i in range(200):
        t = false_caption("add_object", A, B, "above", rng(i))
        assert t.startswith(TRUE + " and a "), "HINT: keep the true caption and extend it."
        assert t.split()[-1] in set(SHAPES) - {"circle", "square"}, "HINT: adding a shape that is there may be true."
        assert t.split()[-2] in COLOUR_NAMES
        tokenize([t])
    with pytest.raises(ValueError):
        false_caption("swap", A, B, "above", rng())


def test_count_captions():
    seen = set()
    for n, i in itertools.product((2, 3, 4, 5), range(40)):
        t, f = count_captions(Obj("cross", "red", 0, 0, 1), n, rng(i))
        assert t == {2: "two", 3: "three", 4: "four", 5: "five"}[n] + " red crosses", "HINT: number, colour, plural."
        assert f.split()[1:] == t.split()[1:]
        seen.add((n, f.split()[0]))
    assert seen == {(2, "three"), (3, "two"), (3, "four"), (4, "three"), (4, "five"), (5, "four")}, \
        "HINT: a neighbour inside 2..5, and both neighbours must occur."


def test_negation_captions():
    absent = set()
    for i in range(300):
        t, f = negation_captions(A, B, rng(i))
        assert f == "a red circle and no square", "HINT: false means that the denied shape is in the image."
        absent.add(t.removeprefix("a red circle and no "))
    assert absent == set(SHAPES) - {"circle", "square"}


def test_choice_accuracy():
    assert choice_accuracy([.3, .2, .5], [.1, .4, .5]) == 0.5, "HINT: one right, one wrong, one tie."
    assert choice_accuracy([1, 1], [1, 1]) == 0.5


def test_wilson():
    low, high = wilson(0.5, 100)
    assert np.isclose(low, .4038, atol=1e-4) and np.isclose(high, .5962, atol=1e-4), "HINT: 50 of 100 gives 0.404 to 0.596."
    low, high = wilson(1.0, 30)
    assert np.isclose(low, 30 / (30 + 1.96**2)) and np.isclose(high, 1), "HINT: 30 of 30 is not proof of 100%."


def test_winoground_worked_examples():
    # rows: caption, columns: image
    assert winoground([[[.31, .33], [.27, .34]]]) == {"text": 1, "image": 0, "group": 0}, \
        "HINT: Lesson 4.4: s(C0,I1) = 0.33 beats s(C0,I0) = 0.31, so the image score fails."
    assert winoground([[[.30, .25], [.32, .29]]]) == {"text": 0, "image": 0, "group": 0}


def test_winoground_chance_by_listing_all_orders():
    s = np.array(list(itertools.permutations(range(4)))).reshape(-1, 2, 2)
    r = winoground(s)
    assert np.isclose(r["text"], 1 / 4) and np.isclose(r["image"], 1 / 4) and np.isclose(r["group"], 1 / 6), \
        "HINT: Lesson 4.4 derives 1/4, 1/4 and 1/6."
    assert winoground(np.ones((3, 2, 2)))["text"] == 0, "HINT: ties are not wins."


def test_swap_loss():
    e = torch.eye(4, dtype=torch.float64)
    u, t, f = 3 * e[:2], 5 * e[:2], 7 * e[2:]
    want = np.log(1 + 3 * np.exp(-10))
    assert np.isclose(float(swap_loss(u, t, f, 10.0)), want), \
        "HINT: each image has 4 candidates here: its caption, one other caption and two false captions."
    worse = float(swap_loss(u, t, torch.stack([e[0], e[1]]), 10.0))
    assert np.isclose(worse, np.log(2 + 2 * np.exp(-10))), "HINT: a false caption equal to the true one costs log 2."
    assert float(swap_loss(u, t, f, 0.0)) == pytest.approx(np.log(4)), "HINT: the scale multiplies all cosines."
