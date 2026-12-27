"""Scales, edges, triangles, normalization, and resolution on the FFT grid."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from banks import bank_stats, filter_bank, hz_to_mel, mel_edges, mel_to_hz

SCALES = ("htk", "kaldi", "slaney")


def test_published_scale_values():
    hint = "HINT: Lesson 2.3 gives these points. Log base? Branch at 1 kHz?"
    assert hz_to_mel(np.array([1000, 4000, 8000]), "htk") == pytest.approx([1000.0, 2146.1, 2840.0], abs=0.05), hint
    assert hz_to_mel(np.array([500, 1000, 2000, 4000, 8000]), "slaney") == \
        pytest.approx([7.5, 15, 25.08, 35.16, 45.25], abs=0.006), hint
    assert hz_to_mel(8000, "kaldi") == pytest.approx(float(hz_to_mel(8000, "htk")), rel=1e-4), hint
    assert hz_to_mel(8000, "kaldi") != hz_to_mel(8000, "htk"), "HINT: use each library's own rounded constant."


@settings(max_examples=60, deadline=None)
@given(st.floats(0, 8000), st.sampled_from(SCALES))
def test_inverse(f, scale):
    assert float(mel_to_hz(hz_to_mel(f, scale), scale)) == pytest.approx(f, abs=1e-6), "HINT: check both branches."


@pytest.mark.parametrize("scale", SCALES)
def test_edges_are_equally_spaced_in_mels(scale):
    e = mel_edges(80, 20, 7600, scale)
    assert len(e) == 82, "HINT: a triangle needs a left and a right neighbour, also the first and the last."
    assert (e[0], e[-1]) == (pytest.approx(20), pytest.approx(7600))
    steps = np.diff(hz_to_mel(e, scale))
    assert steps == pytest.approx(np.full(81, steps[0])), "HINT: equal steps in mels, not in Hz."


def test_first_filter_by_hand():
    """80 Slaney bins: edges 0, 37.24, 74.48 Hz on a 40 Hz grid. Only the 40 Hz bin is inside."""
    plain, scaled = filter_bank(80, 400, norm=None), filter_bank(80, 400)
    assert plain.shape == (80, 201), "HINT: one row per filter, one column per one-sided bin."
    assert np.flatnonzero(plain[0]).tolist() == [1]
    assert plain[0, 1] == pytest.approx((74.48 - 40) / 37.24, abs=1e-3), "HINT: 40 Hz is on the falling side."
    assert scaled[0, 1] / plain[0, 1] == pytest.approx(0.02685, abs=5e-6), "HINT: divide by the full width in Hz."


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("axis", ["hz", "mel"])
def test_neighbouring_triangles_sum_to_one(scale, axis):
    bank, e = filter_bank(40, 512, scale=scale, norm=None, axis=axis), mel_edges(40, 0, 8000, scale)
    grid = np.arange(257) * 31.25
    inside = (grid >= e[1]) & (grid <= e[-2])
    assert bank.min() >= 0
    assert bank.sum(axis=0)[inside] == pytest.approx(np.ones(inside.sum())), \
        "HINT: where one filter falls the next one rises. Are both sides straight on the same axis?"


def test_axis_changes_the_sides_but_not_the_support():
    hz, mel = (filter_bank(23, 512, scale="kaldi", norm=None, fmin=20, axis=a) for a in ("hz", "mel"))
    assert ((hz > 0) == (mel > 0)).all(), "HINT: both start and end at the same edges."
    inner = (hz > 0) & (hz < 1 - 1e-9)
    assert np.abs(hz - mel).max() > 0.01, "HINT: a straight line in mels is a curve in Hz."
    e = mel_edges(23, 20, 8000, "kaldi")
    i, k = np.argwhere(inner & (np.arange(257) * 31.25 < e[1:-1, None]))[-1]
    lo, mid, f = (float(hz_to_mel(v, "kaldi")) for v in (e[i], e[i + 1], k * 31.25))
    assert mel[i, k] == pytest.approx((f - lo) / (mid - lo)), "HINT: measure the distance to each edge in mels."


def test_slaney_area_is_about_one():
    bank = filter_bank(40, 4096)
    areas = bank.sum(axis=1) * 16_000 / 4096
    assert areas == pytest.approx(np.ones(40), abs=0.02), "HINT: the width in the norm is in Hz, not in mels."


def test_defaults_differ_with_the_same_shape():
    a, b = filter_bank(128, 400), filter_bank(128, 400, scale="htk", norm=None)
    assert a.shape == b.shape and np.abs(a - b).max() > 0.5


def test_published_resolution_numbers():
    s80, s128 = bank_stats(80, 400), bank_stats(128, 400)
    hint = "HINT: use the raw triangle heights on the 40 Hz grid."
    assert (s80["min_peak"], s128["min_peak"]) == (pytest.approx(0.481, abs=5e-4), pytest.approx(0.157, abs=5e-4)), hint
    assert (s80["below_1k"], s128["below_1k"]) == (26, 42), "HINT: count centers, not edges."
    assert s80["empty"] == s128["empty"] == 0, hint
    assert s128["single_bin"] > s80["single_bin"] > 0, hint


def test_too_many_filters_for_the_grid():
    s = bank_stats(256, 400)
    raw = filter_bank(256, 400, norm=None)
    assert s["empty"] > 0 and s["min_peak"] == 0, "HINT: an empty filter has peak 0. Do not skip it."
    assert s["empty"] == sum(not row.any() for row in raw)
    assert bank_stats(256, 2048)["empty"] == 0
