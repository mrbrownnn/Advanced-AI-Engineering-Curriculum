"""Bins, bounds, and the audit."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from tokenizer import audit, decode, encode, fit_bounds

LO, HI = np.array([-0.05]), np.array([0.05])
HB = "HINT: redo the worked example of Lesson WM4.2 by hand and compare k, then the centre."


def one(a, bins=256):
    k = encode(np.array([[a]]), LO, HI, bins)
    return int(k[0, 0]), float(decode(k, LO, HI, bins)[0, 0])


def test_worked_example():
    k, back = one(0.0123)
    assert k == 159 and back == pytest.approx(0.0123046875), HB
    k, back = one(0.08)
    assert k == 255 and 0.08 - back == pytest.approx(0.0301953125), HB


def test_both_edges_stay_in_range():
    assert one(0.05)[0] == 255 and one(-0.05)[0] == 0, "HINT: a == hi needs the min(B - 1, .) term."
    assert one(-9.0)[0] == 0 and one(9.0)[0] == 255, "HINT: clip before you bin."


@settings(max_examples=80, deadline=None)
@given(st.floats(-3, 3), st.floats(0.01, 5), st.integers(2, 1024), st.floats(0, 1))
def test_error_bound_inside_the_range(lo, span, bins, where):
    lo_, hi_ = np.array([lo]), np.array([lo + span])
    a = np.array([[lo + where * span]])
    k = encode(a, lo_, hi_, bins)
    assert 0 <= k.min() and k.max() < bins, "HINT: tokens are 0..B-1."
    assert abs(decode(k, lo_, hi_, bins) - a).max() <= span / bins / 2 * (1 + 1e-6) + 1e-12, \
        "HINT: an in-range value is at most half a bin width from its centre."


def test_tokens_survive_a_round_trip():
    k = np.arange(64)[:, None]
    assert (encode(decode(k, LO, HI, 64), LO, HI, 64) == k).all(), "HINT: a bin centre must return to its own bin."


def test_bounds():
    x = np.column_stack([np.arange(101.0), np.arange(101.0) * -2])
    lo, hi = fit_bounds(x, "minmax")
    assert lo.tolist() == [0, -200] and hi.tolist() == [100, 0], "HINT: one pair of bounds per dimension."
    lo, hi = fit_bounds(x, "percentile")
    assert np.allclose(lo, [1, -198]) and np.allclose(hi, [99, -2]), "HINT: 1st and 99th percentile, per dimension."
    with pytest.raises(ValueError):
        fit_bounds(x, "median")
    with pytest.raises(ValueError):
        fit_bounds(np.column_stack([x, np.ones(101)]), "minmax")


def test_audit_counts_clipping_and_keeps_its_cost():
    a = np.array([[0.05], [-0.05], [0.0], [0.08]])
    got = audit(a, LO, HI, 256)
    assert got["clip_rate"][0] == pytest.approx(0.25), "HINT: a value equal to a bound is not clipped."
    assert got["max_abs"][0] == pytest.approx(0.0301953125), \
        "HINT: the error of a clipped value is measured from the original value."
    assert got["mean_abs"].shape == (1,), "HINT: report per dimension."


def test_audit_separates_bias_from_size():
    centres = decode(np.arange(256)[:, None], LO, HI, 256)
    w = 0.1 / 256
    up = audit(centres + 0.25 * w, LO, HI, 256)
    both = audit(np.concatenate([centres + 0.25 * w, centres - 0.25 * w]), LO, HI, 256)
    assert up["signed_mean"][0] == pytest.approx(-0.25 * w), "HINT: signed error is decoded minus original."
    assert both["signed_mean"][0] == pytest.approx(0, abs=1e-12) and both["mean_abs"][0] == pytest.approx(0.25 * w), \
        "HINT: take the absolute value before the mean in one case and not in the other."
