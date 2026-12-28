"""BREAK: starter/bugged_levels.py runs and prints believable numbers. They are not all right."""
import numpy as np

from bugged_levels import compare_levels

HINT = ("HINT: build two tiny images whose difference you know by hand. "
        "Then swap the two arguments and compare the answers.")


def test_known_differences():
    gold = np.full((2, 2, 3), 100, np.uint8)
    for step in (3, -3):
        got = compare_levels((gold.astype(int) + step).astype(np.uint8), gold)
        assert (got["mean"], got["max"], got["rho"]) == (3.0, 3, 1.0), f"{got} for a difference of {step}. {HINT}"


def test_extremes_and_order():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 256, (2, 8, 8, 3), np.uint8)
    a[0, 0, 0], b[0, 0, 0] = 0, 255
    assert compare_levels(a, b) == compare_levels(b, a), HINT
    assert compare_levels(a, b)["max"] == 255 and not compare_levels(a, b)["within_bounds"], HINT


def test_bounds_still_apply():
    gold = np.full((10, 10, 3), 100, np.uint8)
    one = gold.copy()
    one[0, 0, 0] = 84
    assert not compare_levels(one, gold)["within_bounds"], "HINT: 16 levels is above the maximum of 15."
    one[0, 0, 0] = 85
    assert compare_levels(one, gold)["within_bounds"], "HINT: at most 15 is allowed."
