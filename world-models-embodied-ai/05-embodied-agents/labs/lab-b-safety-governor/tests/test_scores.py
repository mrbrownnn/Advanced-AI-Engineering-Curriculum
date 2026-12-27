import pytest

from scores import spl, wilson


def test_spl():
    three = [(1, 10, 12.5), (0, 5, 9), (1, 8, 8)]
    assert spl(three) == pytest.approx(0.6), "HINT: divide by all episodes, not by the successes."
    assert spl(three + [(1, 4, 8)]) == pytest.approx(0.575)
    assert spl([(1, 8, 7.9)]) == 1.0, "HINT: noise in the length must not give more than 1."


def test_wilson():
    assert wilson(17, 20) == pytest.approx((0.640, 0.948), abs=1e-3)
    assert wilson(20, 20) == pytest.approx((0.839, 1.0), abs=1e-3), "HINT: 20 of 20 is not certainty."
    assert wilson(0, 20) == pytest.approx((0.0, 0.161), abs=1e-3)
