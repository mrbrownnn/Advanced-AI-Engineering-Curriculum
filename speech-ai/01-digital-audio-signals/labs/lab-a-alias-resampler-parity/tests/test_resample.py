"""Aliasing, the worked resampler numbers of Lesson 1.3, and what every correct resampler must do."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from measure import tone_level_db
from resample import PRESETS, Preset, alias_frequency, downmix, kernel_plan, phase_kernels, pick_nearest, resample
from signals import tone

TA = PRESETS["torchaudio hann"]


@pytest.mark.parametrize("f, fs, want", [(5000, 8000, 3000), (30000, 44100, 14100), (7000, 8000, 1000),
                                         (12000, 16000, 4000), (9000, 16000, 7000), (3000, 8000, 3000)])
def test_alias_worked_numbers(f, fs, want):
    assert alias_frequency(f, fs) == want, "HINT: Lesson 1.1 rounds f / fs. Subtracting fs once is not enough."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 100_000), st.sampled_from([8000, 16000, 44100]))
def test_alias_gives_the_same_samples(f, fs):
    fa = alias_frequency(f, fs)
    assert 0 <= fa <= fs / 2, "HINT: the apparent frequency is always in band."
    n = np.arange(200)
    assert np.allclose(np.cos(2 * np.pi * f * n / fs), np.cos(2 * np.pi * fa * n / fs), atol=1e-6), \
        "HINT: the two cosines must agree at every sample instant."


@pytest.mark.parametrize("fin, fout, want", [
    (44100, 16000, (441, 160, 17, 475, 7920)), (48000, 16000, (3, 1, 19, 41, 7920)),
    (22050, 16000, (441, 320, 9, 459, 7920)), (32000, 16000, (2, 1, 13, 28, 7920)),
    (16000, 8000, (2, 1, 13, 28, 3960)), (8000, 16000, (1, 2, 7, 15, 3960))])
def test_plan_worked_numbers(fin, fout, want):
    p = kernel_plan(fin, fout, TA)
    assert (p.orig, p.new, p.width, p.taps) == want[:4], "HINT: Lesson 1.3 table. The half-width rounds up."
    assert p.cutoff_hz == pytest.approx(want[4]), "HINT: a fraction of the LOWER Nyquist frequency."


def test_plan_uses_the_preset():
    assert round(kernel_plan(44100, 16000, PRESETS["kaiser_best"]).cutoff_hz) == 7339, "HINT: use preset.rolloff."
    assert kernel_plan(44100, 16000, PRESETS["swr"]).cutoff_hz == pytest.approx(7760), "HINT: use preset.rolloff."


def test_kernel_values():
    # 2:1 with W = 2 and rho = 1: u is a multiple of 1/2, so the weights are easy to check by hand.
    pre = Preset(2, 1.0, "hann")
    k = phase_kernels(kernel_plan(2, 1, pre), pre)
    assert k.shape == (1, 10), "HINT: shape is [new, taps]."
    centre = k[0, 4]
    assert centre == pytest.approx(0.5), "HINT: at distance 0 the weight is r, which keeps the DC gain at 1."
    assert k[0, 5] == k[0, 3] == pytest.approx(0.5 * (2 / math.pi) * math.cos(math.pi / 8) ** 2), \
        "HINT: recompute the weight at u = 1/2 by hand. Is the window argument u / zeros?"
    kai = Preset(2, 1.0, "kaiser", 3.0)
    assert phase_kernels(kernel_plan(2, 1, kai), kai)[0, 5] == pytest.approx(
        0.5 * (2 / math.pi) * np.i0(3 * math.sqrt(1 - 1 / 16)) / np.i0(3)), "HINT: Kaiser window at v = 1/4."


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("fin, fout", [(44100, 16000), (48000, 16000), (8000, 16000), (22050, 16000)])
def test_low_tone_passes_with_no_delay(name, fin, fout):
    x = tone(700, fin, 0.1, 0.5, phase=0.4)
    y = resample(x, fin, fout, PRESETS[name])
    assert len(y) == math.ceil(len(x) * fout / fin), "HINT: the length rule is in the docstring."
    want = tone(700, fout, len(y) / fout, 0.5, phase=0.4)
    err = np.abs(y - want)[200:-200].max()
    assert err < 0.005, (f"{name} {fin}->{fout}: error {err:.4f}. HINT: a constant ratio means a gain error; an error "
                         "that repeats every `new` samples means a phase error.")


def test_last_partial_block_is_kept():
    x = np.ones(1000)
    y = resample(x, 44100, 16000, TA)
    assert len(y) == 363 and y[-20] == pytest.approx(1, abs=0.02), "HINT: pad enough zeros for the last block."
    same = resample(x, 16000, 16000, TA)
    assert np.array_equal(same, x) and same is not x, "HINT: equal rates mean no filter at all."


def test_filter_suppresses_what_slicing_folds():
    x = tone(12000, 48000, 0.25)
    folded = pick_nearest(x, 48000, 16000)
    assert np.array_equal(folded, x[::3]), "HINT: an integer ratio is plain slicing."
    assert tone_level_db(folded, 4000, 16000) == pytest.approx(0, abs=0.1), "HINT: slicing keeps the alias at full level."
    for name, limit in (("torchaudio hann", -50), ("kaiser_best", -110), ("swr", -80)):
        got = tone_level_db(resample(x, 48000, 16000, PRESETS[name])[400:-400], 4000, 16000)
        assert got < limit, f"{name}: alias at {got:.0f} dB. HINT: is the window applied, and the cutoff the lower one?"


def test_pick_nearest_fractional_ratio():
    x = np.arange(100.0)
    y = pick_nearest(x, 44100, 16000)
    assert len(y) == 37 and list(y[:5]) == [0, 3, 6, 8, 11], "HINT: round n * 2.75625."


def test_downmix_rule():
    left = np.stack([np.array([1.0, -0.5]), np.zeros(2)], axis=1)
    assert np.allclose(downmix(left, 1.0), [0.5, -0.25]), "HINT: Lesson 1.4: s16 output gives 0.5 each."
    assert np.allclose(downmix(left, None), left[:, 0] * math.sqrt(0.5)), "HINT: float output keeps 0.7071."
    assert np.allclose(downmix(np.ones((3, 2)), 2.0), math.sqrt(2)), "HINT: only scale when the sum exceeds maxval."
    anti = np.stack([left[:, 0], -left[:, 0]], axis=1)
    assert np.allclose(downmix(anti, 1.0), 0), "HINT: antiphase channels cancel."
