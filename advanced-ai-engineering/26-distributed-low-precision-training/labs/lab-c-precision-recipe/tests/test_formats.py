import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from formats import BF16, E2M1, E4M3, E5M2, INT4, accumulate, quantize

HGRID = "HINT: list the values around this one. How far apart are they, and which of the two is nearer?"
HSUB = "HINT: below the smallest normal value the spacing no longer shrinks."


def grid(fmt, top_exponent):
    """Every nonnegative value of the format, written out from the definition."""
    emin, n = 1 - fmt.bias, 2 ** fmt.man_bits
    values = [f / n * 2.0 ** emin for f in range(n)]
    values += [(1 + f / n) * 2.0 ** e for e in range(emin, top_exponent + 1) for f in range(n)]
    return np.array([v for v in values if v <= fmt.max])


GRIDS = [(E4M3, grid(E4M3, 8)), (E5M2, grid(E5M2, 15)), (E2M1, grid(E2M1, 2)), (INT4, np.arange(8.0))]


def test_ranges_from_lesson_26_5():
    assert quantize([1e9, -1e9], E4M3).tolist() == [448, -448], "HINT: too large values saturate, with their sign."
    assert quantize(1e9, E5M2) == 57344 and quantize(448.0, E4M3) == 448, "HINT: the largest value itself is allowed."


@pytest.mark.parametrize("fmt,values", GRIDS, ids=lambda x: getattr(x, "name", ""))
def test_nearest_value_for_the_whole_range(fmt, values):
    assert np.array_equal(quantize(values, fmt), values), f"{fmt.name}: values of the format must not change. {HGRID}"
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(0, 1.2 * fmt.max, 3000), np.exp(rng.uniform(np.log(values[1] / 4), np.log(fmt.max), 3000))])
    want = np.abs(x[:, None] - values).min(1)
    got = np.abs(quantize(-x, fmt) + x)
    bad = np.flatnonzero(~np.isclose(got, want, rtol=1e-12, atol=0))
    assert not len(bad), f"{fmt.name}: {x[bad[:1]]} is not rounded to the nearest value. {HGRID} {HSUB}"


@pytest.mark.parametrize("fmt,values", GRIDS, ids=lambda x: getattr(x, "name", ""))
def test_ties_go_to_the_even_code(fmt, values):
    middle = (values[:-1] + values[1:]) / 2
    even = np.where(np.arange(len(middle)) % 2 == 0, values[:-1], values[1:])
    assert np.array_equal(quantize(middle, fmt), even), f"{fmt.name}. HINT: a tie goes to the even last bit."


def test_stochastic_rounding_is_unbiased():
    x = np.full(40000, 1.1)
    got = quantize(x, E2M1, np.random.default_rng(1))
    assert set(got.tolist()) == {1.0, 1.5}, "HINT: only the two neighbours are possible."
    assert got.mean() == pytest.approx(1.1, abs=0.01), "HINT: the chance to go up is the distance in steps."
    assert quantize(1.1, E2M1) == 1.0 and quantize(7.9, E2M1, np.random.default_rng(1)) == 6, HGRID


def test_accumulator_stalls():
    assert accumulate([1.0] * 1000, None) == 1000, "HINT: no rounding without a format."
    assert accumulate([1.0] * 1000, E4M3) == 16, "HINT: 16 + 1 lies between 16 and 18. Where does a tie go?"
    assert accumulate([1.0] * 1000, BF16) == 256, "HINT: round after EVERY addition."
    assert accumulate([3.0, 200.0, -200.0], E4M3) == 8, "HINT: 203 is not a value of E4M3."


@settings(max_examples=50, deadline=None)
@given(st.floats(-1e4, 1e4))
def test_bf16_has_a_small_relative_error(x):
    assert abs(float(quantize(x, BF16)) - x) <= abs(x) * 2 ** -8 + 1e-39, HGRID
