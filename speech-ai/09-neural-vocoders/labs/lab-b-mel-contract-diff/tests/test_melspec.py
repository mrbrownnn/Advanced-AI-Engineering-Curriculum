"""The mel arithmetic of Lesson 9.5."""
from dataclasses import replace

import numpy as np
import pytest

from contract import BIGVGAN_V2, HIFIGAN_V1, VOCOS, MelContract, stft_power1
from melspec import band_points, filterbank, hz_to_mel, log_mel, mel_to_hz

HTK80 = replace(HIFIGAN_V1, scale="htk")
HCENTRE = "HINT: band j is centred on point j + 1 of n_mels + 2 points."
TONE = np.sin(2 * np.pi * 1722 * np.arange(22050) / 22050)


def test_scales():
    assert hz_to_mel(8000, "slaney") == pytest.approx(45.25, abs=0.005), "HINT: the log step is per mel above 15."
    assert hz_to_mel(11025, "slaney") == pytest.approx(49.91, abs=0.005)
    assert hz_to_mel(1000, "slaney") == pytest.approx(15) and hz_to_mel(500, "slaney") == pytest.approx(7.5)
    assert hz_to_mel(700, "htk") == pytest.approx(2595 * np.log10(2)), "HINT: HTK uses log base 10."
    f = np.array([0.0, 40, 999, 1000, 1001, 7000, 12000])
    for scale in ("htk", "slaney"):
        assert mel_to_hz(hz_to_mel(f, scale), scale) == pytest.approx(f), "HINT: the inverse must also switch form."


@pytest.mark.parametrize("contract, bands, want", [
    (HIFIGAN_V1, (20, 40, 60, 70, 79), (782, 1722, 3711, 5449, 7699)),
    (BIGVGAN_V2, (20, 40, 60, 70, 79), (863, 2025, 4725, 7218, 10568)),
    (HTK80, (40, 70, 79), (1806, 5674, 7734)),
    (replace(HTK80, f_max=None), (40, 70), (2215, 7579))])
def test_band_centres(contract, bands, want):
    got = band_points(contract)[1:-1][list(bands)]
    assert np.round(got).tolist() == list(want), HCENTRE


def test_filterbank_shape_and_support():
    for c in (HIFIGAN_V1, BIGVGAN_V2, VOCOS):
        bank, points = filterbank(c), band_points(c)
        bins = np.arange(c.n_fft // 2 + 1) * c.sample_rate / c.n_fft
        assert bank.shape == (c.n_mels, c.n_fft // 2 + 1) and (bank >= 0).all()
        for j in (0, c.n_mels // 2, c.n_mels - 1):
            on = bins[bank[j] > 0]
            assert points[j] < on.min() and on.max() < points[j + 2], "HINT: a triangle is zero outside its edges."


def test_slaney_norm_is_a_constant_per_band():
    peak = filterbank(replace(HIFIGAN_V1, norm=None))
    ratio = filterbank(HIFIGAN_V1)[[0, 79]].max(axis=1) / peak[[0, 79]].max(axis=1)
    assert ratio == pytest.approx([0.02685, 0.00338], abs=6e-6), "HINT: 2 / (upper edge - lower edge), in Hz."
    assert 0.8 < peak[60:].max() <= 1, "HINT: with norm None the triangles peak at 1."


def test_custom_fmin_and_fft_size():
    c = MelContract(n_fft=512, window=("hann", 512), f_min=100.0, n_mels=20)
    assert band_points(c)[[0, -1]] == pytest.approx([100, 8000]) and filterbank(c).shape == (20, 257)


def test_log_mel_order_of_operations():
    m1, m2 = log_mel(TONE, HIFIGAN_V1), log_mel(TONE, replace(HIFIGAN_V1, power=2.0))
    want = np.log(np.maximum(filterbank(HIFIGAN_V1)[40] @ stft_power1(TONE, HIFIGAN_V1)[:, 9] ** 2, 1e-5))
    assert m2[40, 9] == pytest.approx(want), "HINT: the power acts on the STFT, before bands are summed."
    assert m1.shape == (80, 86) and m1[:, 40].argmax() == 40, "HINT: a tone at a band centre lights that band."


def test_silence_sits_on_the_floor():
    zero = np.zeros(4096)
    assert log_mel(zero, HIFIGAN_V1) == pytest.approx(-11.513, abs=1e-3), "HINT: clamp, then natural log."
    assert log_mel(zero, VOCOS) == pytest.approx(-16.118, abs=1e-3), "HINT: the floor is part of the contract."
