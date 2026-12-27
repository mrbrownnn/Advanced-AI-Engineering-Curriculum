"""The probe must find the reach of functions it knows nothing about."""
import numpy as np
import pytest
import torch

from masks import lookahead_frames, stack_reads
from probe import change_profile, measured_lookahead, reach_before
from toy_encoder import ToyEncoder

X = np.random.default_rng(0).standard_normal((40, 8))


def shift(n):
    """Output i reads input i + n only."""
    return lambda x: np.concatenate([x[n:], np.zeros((n, x.shape[1]))])


def test_change_profile():
    before = X.copy()
    p = change_profile(lambda x: x, X, 30)
    assert (X == before).all(), "HINT: copy the input before you change it."
    assert p.shape == (40,) and (p[:30] == 0).all() and (p[30:] > 0).all(), "HINT: change all frames from `first`."
    late = change_profile(lambda x: np.repeat(x[-1:], len(x), 0), X, 5)
    assert (late > 0).all(), "HINT: an output may depend on the last frame only."


def test_reach_before():
    assert reach_before(shift(0), X, 20) == 0 and reach_before(shift(3), X, 20) == 3, "HINT: count from `first`."
    assert reach_before(lambda x: x * 0, X, 20) == 0, "HINT: nothing may change at all."

    def hole(x):
        y = x.copy()
        y[5] = x.sum(0)
        return y

    assert reach_before(hole, X, 20) == 15, "HINT: the earliest changed output counts, even with unchanged ones after it."
    tiny = lambda x: x + 1e-6 * x.sum(0)
    assert reach_before(tiny, X, 20) == 20, "HINT: a small change is still a dependency. Compare with tol, not by eye."


def test_measured_lookahead():
    assert measured_lookahead(shift(4), X)[:36].tolist() == [4] * 36, "HINT: keep the largest p - i, not the first."
    assert measured_lookahead(lambda x: np.cumsum(x, 0), X).tolist() == [0] * 40


@pytest.mark.parametrize("mode", ["causal", "symmetric", "chunk"])
def test_probe_agrees_with_mask_arithmetic(mode):
    model = ToyEncoder(layers=2, kernel=5, mode=mode).double()

    def encode(x):
        with torch.no_grad():
            return model(torch.as_tensor(x), chunk=8).numpy()

    got = measured_lookahead(encode, X)
    assert got.tolist() == lookahead_frames(stack_reads(40, 2, 5, mode, 8)).tolist(), \
        "HINT: two independent routes to the same number. Which one disagrees with a one-layer model?"
