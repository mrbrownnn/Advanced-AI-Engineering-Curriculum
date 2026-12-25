import pytest

import boundary
import quality

MARGINS = {"qa": 2, "ocr": 2, "chart": 2}


def test_lesson_table():
    table = {"px200704": (252, -1.1, -14.0, -6.2), "px401408": (480, -0.8, -5.5, -2.4),
             "px1003520": (1222, -0.4, -1.6, -0.9), "px12845056": (2691, 0, 0, 0)}
    s = {k: {"positions": n, "lower": {"qa": a, "ocr": b, "chart": c}} for k, (n, a, b, c) in table.items()}
    assert boundary.cheapest_admissible(s, MARGINS) == "px1003520", "HINT: Lesson 21.6 worked example."
    assert boundary.cheapest_admissible(s, {"qa": 2}) == "px200704", "HINT: only declared slices decide."
    assert boundary.cheapest_admissible(s, {"qa": -1, "ocr": -1, "chart": -1}) is None, \
        "HINT: nothing may be admissible."


def test_margin_edge_and_missing_slice():
    assert boundary.admissible({"a": -2.0}, {"a": 2.0}), "HINT: exactly on the margin passes."
    assert not boundary.admissible({"a": -2.01, "b": 5.0}, {"a": 2.0, "b": 2.0}), "HINT: no averaging."
    with pytest.raises(KeyError):
        boundary.admissible({"a": 0.0}, {"a": 2.0, "b": 2.0})


def test_bootstrap_is_paired():
    base = [1, 0] * 200
    assert boundary.paired_lower_bound(base, base) == 0.0, \
        "HINT: identical answers on identical items have no uncertainty. Are the pairs kept together?"


def test_bootstrap_bound():
    base = [1] * 400
    worse = [0] * 40 + [1] * 360
    lo = boundary.paired_lower_bound(base, worse)
    assert -14.0 < lo < -11.0, "HINT: mean delta -10 points; the lower end sits about 3 points below."
    small = boundary.paired_lower_bound(base[::8], worse[::8])
    assert small < lo, "HINT: fewer items, wider interval."
    with pytest.raises(ValueError):
        boundary.paired_lower_bound([1], [1, 0])


def test_suite_is_paired():
    suite = quality.make_suite(300, seed=1)
    for res in suite.values():
        for a, b in zip(res["px401408"], res["px12845056"]):
            assert a <= b, "HINT: given generator property; do not edit quality.py."
