"""The state (m, l, accumulator) against the Lesson 5.1 published numbers."""
import warnings

import numpy as np
import pytest

from tiled_attention import finalize, init_state, update

HOLD = "HINT: the stored state is relative to the maximum at the time it was stored. What if the maximum moved?"
HNEG = "HINT: what is the largest score of an empty set of keys?"
HMASK = "HINT: a row can meet a fully masked tile before it has seen any key. What is inf - inf?"


def fold(scores, values, cuts, dtype=np.float64):
    s = np.atleast_2d(np.asarray(scores, dtype))
    v = np.asarray(values, dtype)
    v = v[:, None] if v.ndim == 1 else v
    st, states = init_state(s.shape[0], v.shape[1], dtype), []
    for lo, hi in zip([0, *cuts], [*cuts, s.shape[1]]):
        st = update(st, s[:, lo:hi], v[lo:hi])
        states.append(st)
    return states


def test_worked_example_tile_by_tile():
    one, two = fold([1, 3, 2, 5], [10, 20, 30, 40], [2])
    assert one.m[0] == 3 and one.l[0] == pytest.approx(1.1353353, abs=1e-7), f"after tile 1. {HOLD}"
    assert one.acc[0, 0] == pytest.approx(21.3533528, abs=1e-6), f"after tile 1. {HOLD}"
    assert two.m[0] == 5 and two.l[0] == pytest.approx(1.2034380, abs=1e-7), f"after tile 2. {HOLD}"
    assert two.acc[0, 0] == pytest.approx(44.3834741, abs=1e-6), \
        f"the accumulator here is the unscaled form. {HOLD}"
    out, lse = finalize(two)
    assert out[0, 0] == pytest.approx(36.88057, abs=1e-5), "HINT: divide by the normalizer once, at the end."
    assert lse[0] == pytest.approx(5.18518, abs=1e-5), "HINT: log of a sum of exp(s), written with m and l."


def test_guided_practice_and_tile_order():
    out, _ = finalize(fold([0, 2, 4, 1], [1, 2, 3, 4], [2])[-1])
    assert out[0, 0] == pytest.approx(2.89847, abs=1e-5), HOLD
    swapped, _ = finalize(fold([4, 1, 0, 2], [3, 4, 1, 2], [2])[-1])
    assert swapped[0, 0] == pytest.approx(out[0, 0], abs=1e-12), HOLD


def test_all_negative_scores():
    last = fold([-9, -7, -8, -6], [1, 2, 3, 4], [2])[-1]
    assert last.m[0] == -6, f"running maximum. {HNEG}"
    e = np.exp([-3.0, -1.0, -2.0, 0.0])
    assert last.l[0] == pytest.approx(e.sum(), rel=1e-12), HNEG


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_scores_stay_finite(dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, lse = finalize(fold([-1e4, 1e4, 0, 1e4], [1, 2, 3, 4], [1, 2], dtype)[-1])
    assert out[0, 0] == pytest.approx(3.0), "HINT: subtract the running maximum before taking exp."
    assert np.isfinite(lse[0]), "HINT: log(sum(exp(s))) overflows; m + log(l) does not."
    assert out.dtype == dtype, "HINT: keep the input dtype; a silent upcast hides rounding you want to see."


def test_masked_tiles_before_and_after_the_first_key():
    inf = -np.inf
    s = [[inf, inf, 1, 2], [1, 2, inf, inf], [inf, inf, inf, inf]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, lse = finalize(fold(s, [1, 2, 1, 2], [2])[-1])
    assert np.isfinite(out).all(), HMASK
    assert out[0, 0] == pytest.approx(out[1, 0]), HMASK
    assert out[2, 0] == 0 and lse[2] == inf, "HINT: the contract defines a query with no visible key."
