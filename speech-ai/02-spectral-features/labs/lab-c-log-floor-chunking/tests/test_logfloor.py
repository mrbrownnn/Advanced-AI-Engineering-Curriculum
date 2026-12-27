"""Log, floors, scaling, chunking and PCEN."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from logfloor import (chunks, clamped_fraction, log_energy, pcen, scale, scale_per_chunk, smoothing)


def energies(seed=0, bins=6, frames=40, low=-9, high=1):
    return 10 ** np.random.default_rng(seed).uniform(low, high, (bins, frames))


def test_log_floor():
    e = np.array([[0.0, 1e-12, 1e-10, 1.0, 100.0]])
    assert log_energy(e).tolist() == [[-10, -10, -10, 0, 2]], "HINT: clamp the energy at 1e-10 before the log."
    assert log_energy(e, "ln")[0, 4] == pytest.approx(4.60517), "HINT: ln is 2.303 times log10."


def test_published_scale_values():
    hint = "HINT: Lesson 2.4 worked example. The floor moves with the peak."
    assert scale(np.array([[0.0, -20.0, -8.0]])).tolist() == [[1.0, -1.0, -1.0]], hint
    assert scale(np.array([[2.0, -20.0]])).tolist() == [[1.5, -0.5]], hint
    assert scale(np.array([[-0.8686, 0.0]]))[0, 0] == pytest.approx(0.7829, abs=1e-4), hint
    assert scale(np.array([[-9.0]]), peak=0.0).tolist() == [[-1.0]], "HINT: use the given peak, not your own maximum."
    x = np.array([[-20.0, 0.0]])
    scale(x)
    assert x[0, 0] == -20, "HINT: do not change the input in place."


@settings(max_examples=40, deadline=None)
@given(st.floats(0.05, 30), st.integers(0, 50))
def test_gain_is_an_offset_when_nothing_hits_the_absolute_floor(gain, seed):
    e = energies(seed, low=-6)
    shift = scale(log_energy(e * gain ** 2)) - scale(log_energy(e))
    assert shift == pytest.approx(np.full(e.shape, math.log10(gain) / 2), abs=1e-9), \
        "HINT: power grows with gain squared, and the relative floor moves by the same amount."


def test_clamped_fraction():
    log_e = np.array([[0.0, -8.0, -8.1, -9.0]])
    assert clamped_fraction(log_e) == 0.5, "HINT: a value exactly on the floor is not raised."
    assert clamped_fraction(log_e, peak=1.0) == 0.75


def test_chunks_cover_every_frame():
    parts = chunks(23, 10)
    assert [list(range(23))[c] for c in parts] == [list(range(10)), list(range(10, 20)), [20, 21, 22]], \
        "HINT: the last chunk may be short."
    assert len(chunks(20, 10)) == 2


def test_per_chunk_floor():
    log_e = np.full((2, 30), -7.0)
    log_e[0, 5], log_e[1, 15], log_e[1, 25] = 3.0, 0.0, 0.0
    whole, split = scale(log_e), scale_per_chunk(log_e, 10)
    assert split.shape == whole.shape
    assert np.array_equal(split[:, :10], whole[:, :10]), "HINT: the chunk that holds the peak cannot change."
    assert whole[0, 20] == -0.25 and split[0, 20] == -0.75, "HINT: each chunk uses only its own maximum."
    assert np.array_equal(scale_per_chunk(log_e, 30), whole)


def test_pcen_smoothing_coefficient():
    assert smoothing(0.4, 16_000, 160) == pytest.approx(0.02469, abs=1e-5), "HINT: 0.4 s is 40 frames here."
    assert smoothing(0.4, 22_050, 512) == pytest.approx(0.0564, abs=1e-4)


def test_pcen_by_hand():
    e = np.array([[4.0, 4.0, 1.0], [0.0, 0.0, 0.0]])
    out = pcen(e, s=0.5, alpha=1.0, delta=2.0, r=0.5, eps=0.0 + 1e-12)
    assert out[0, :2] == pytest.approx([math.sqrt(3) - math.sqrt(2)] * 2, abs=1e-6), \
        "HINT: a constant input starts in steady state, so M equals E."
    assert out[0, 2] == pytest.approx(math.sqrt(1 / 2.5 + 2) - math.sqrt(2), abs=1e-6), \
        "HINT: M(t) already contains frame t."
    assert out[1] == pytest.approx([0, 0, 0]), "HINT: silence maps to 0."


def test_pcen_is_nearly_gain_free_and_causal():
    e = energies(3, low=-1, high=2, frames=80)
    change = np.abs(pcen(100 * e) - pcen(e)).max()
    assert change < 0.1 * np.ptp(pcen(e)), "HINT: which term divides the loudness out?"
    later = e.copy()
    later[:, 50:] *= 1000
    assert np.array_equal(pcen(later)[:, :50], pcen(e)[:, :50]), "HINT: frame t may not depend on later frames."
