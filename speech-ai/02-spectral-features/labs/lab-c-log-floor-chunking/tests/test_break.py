"""BREAK: starter/bugged_stream.py claims that its final matrix equals the offline one.

Needs your log_energy and scale. Measure the claim, find the cause, and fix it in place.
"""
import numpy as np
import pytest

from bugged_stream import StreamingFeatures
from logfloor import log_energy, scale

HINT = ("HINT: compare finish() with scale() on inputs that differ in one property at a time: length, chunk "
        "size, position of the loudest frame, gain. Which property decides? Then look at the smallest output.")


def energies(level, seed=4):
    rng = np.random.default_rng(seed)
    return 10 ** (level + rng.uniform(-10, 0, (8, 60)) * np.linspace(0.3, 1, 60)[::-1])


def stream(e, sizes):
    s, at = StreamingFeatures(), 0
    out = []
    for n in sizes:
        out.append(s.push(e[:, at:at + n]))
        at += n
    return np.concatenate(out, axis=1), s.finish()


@pytest.mark.parametrize("sizes", [[60], [10] * 6, [7, 23, 1, 29]])
def test_final_features_equal_offline(sizes):
    worst = 0.0
    for level in (2.0, 0.0, -1.0, -3.0):
        e = energies(level)
        final, want = stream(e, sizes)[1], scale(log_energy(e))
        assert final.shape == want.shape
        worst = max(worst, float(np.abs(final - want).max()))
    assert worst < 1e-12, f"largest difference {worst:.3f} for chunks {sizes}. {HINT}"


def test_provisional_features_do_not_wait_for_the_future():
    e = energies(0.0)
    later = e.copy()
    later[:, 30:] *= 1e4
    a, b = stream(e, [10] * 6)[0], stream(later, [10] * 6)[0]
    assert np.array_equal(a[:, :30], b[:, :30]), "HINT: push() must still answer from what it has heard."
    first = scale(log_energy(e[:, :10]))
    assert np.abs(a[:, :10] - first).max() < 1e-12, f"the first push differs from scale() on it. {HINT}"
