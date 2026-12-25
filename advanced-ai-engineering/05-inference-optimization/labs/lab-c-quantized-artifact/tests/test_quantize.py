"""Rounding, clipping, scales, packing, and the smoothing identity."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from quantize import (dequantize, expand, fit_group_scales, pack_int4, quantize, smooth,
                      smoothing_factors, unpack_int4)

HREG = "HINT: is the value inside the representable range? The two error regimes behave differently."


def test_worked_values_rounding_and_clipping():
    q = quantize(np.array([0.37, 0.52, -0.52, 0.0]), 0.05, 0, -8, 7)
    assert q.tolist() == [7, 7, -8, 0], HREG
    np.testing.assert_allclose(dequantize(q, 0.05, 0)[:2], [0.35, 0.35], atol=1e-7, err_msg=HREG)


def test_zero_point_represents_real_zero():
    z, s = 100, 0.1
    q = quantize(np.array([0.0, -10.0, 15.5, 99.0, -99.0]), s, z, 0, 255)
    assert q.tolist() == [100, 0, 255, 255, 0], "HINT: shift by the zero point before you clamp."
    assert dequantize(q, s, z)[0] == 0, "HINT: x_hat = s * (q - z)."


@settings(max_examples=50, deadline=None)
@given(st.floats(0.01, 10), st.integers(0, 255), st.integers(0, 1000))
def test_error_bound_inside_the_range(s, z, seed):
    x = np.random.default_rng(seed).uniform(s * (0 - z), s * (255 - z), 50)
    err = np.abs(dequantize(quantize(x, s, z, 0, 255), s, z) - x)
    assert err.max() <= s / 2 * 1.001 + 1e-4, f"error {err.max()} above s/2 = {s / 2}. {HREG}"


def test_group_scales_short_and_zero_groups():
    w = np.array([[1.0, -7.0, 0, 0, 14.0], [0.7, 0.1, 3.5, 0, 0]], np.float32)
    s = fit_group_scales(w, 4, 2)
    assert s.shape == (2, 3), "HINT: five columns in groups of two make three groups."
    np.testing.assert_allclose(s, [[1, 1, 2], [0.1, 0.5, 1]], rtol=1e-3,
                               err_msg="HINT: the largest magnitude in each group maps to +7 or -7.")
    assert s.dtype == np.float16, "HINT: return what the artifact will store."
    assert expand(s, 2, 5).shape == (2, 5)


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 5), st.integers(1, 17), st.integers(0, 1000))
def test_pack_roundtrip(rows, cols, seed):
    q = np.random.default_rng(seed).integers(-8, 8, (rows, cols))
    p = pack_int4(q)
    assert p.dtype == np.uint8 and p.shape == (rows, (cols + 1) // 2), "HINT: two codes per byte, each row padded."
    np.testing.assert_array_equal(unpack_int4(p, cols), q, err_msg="HINT: check a negative code and an odd width.")


def test_pack_layout_and_range():
    assert pack_int4(np.array([[1, -1, 7]])).tolist() == [[0xF1, 0x07]], "HINT: column 0 is the low nibble."
    with pytest.raises(ValueError):
        pack_int4(np.array([[8, 0]]))


def test_smoothing_moves_range_but_keeps_the_function():
    x, w = np.array([[40, 0.5]]), np.array([[0.1, 0.2]])
    x2, w2 = smooth(x, w, np.array([8.0, 1.0]))
    np.testing.assert_allclose(x2, [[5, 0.5]], err_msg="HINT: Lesson 5.4 step 2.")
    np.testing.assert_allclose(w2, [[0.8, 0.2]], err_msg="HINT: Lesson 5.4 step 2.")
    assert (x2 @ w2.T).item() == pytest.approx(4.1), "HINT: each factor must cancel in the product."


def test_smoothing_factors_rule_and_dead_channels():
    f = smoothing_factors(np.array([40, 0.5, 0, 3]), np.array([0.1, 0.2, 1, 0]), 0.5)
    np.testing.assert_allclose(f, [20, np.sqrt(2.5), 1, 1], rtol=1e-6,
                               err_msg="HINT: loud activations and small weights both push the factor up.")
    np.testing.assert_allclose(smoothing_factors(np.array([4.0]), np.array([0.5]), 1.0), [4.0],
                               err_msg="HINT: at alpha = 1 the weights play no part.")
