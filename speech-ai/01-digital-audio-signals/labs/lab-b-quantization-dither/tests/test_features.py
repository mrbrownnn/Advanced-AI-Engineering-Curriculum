"""Scale conventions, the order of operations, and the difference table."""
import numpy as np
import pytest

from features import (FLOOR, HOP, MELS, WIN, difference_by_level, frame_dbfs, log_mel, mel_energies,
                      port_dither)
from signals import tone

NOISE = np.random.default_rng(0).standard_normal(8000)


def test_port_dither():
    assert port_dither(1.0, 32768, 1.0) == pytest.approx(3.05e-5, abs=1e-7), "HINT: Lesson 1.2, worked example."
    assert port_dither(port_dither(0.5, 32768, 1), 1, 32768) == pytest.approx(0.5), "HINT: porting back must undo it."


def test_energy_scales_with_power():
    assert np.allclose(mel_energies(3 * NOISE), 9 * mel_energies(NOISE)), "HINT: energies are squared magnitudes."
    assert mel_energies(NOISE).shape == (1 + (8000 - WIN) // HOP, MELS), "HINT: use frames() and mel_matrix()."


def test_dc_and_first_sample():
    assert np.allclose(mel_energies(NOISE + 50), mel_energies(NOISE)), "HINT: remove each frame's mean."
    x = np.zeros(WIN)
    x[0], x[1] = 1.0, -1.0              # zero mean, so step 2 changes nothing
    import features
    y = np.concatenate([[0.03], [-1.97], [0.97], np.zeros(WIN - 3)]) * features.WINDOW
    want = np.abs(np.fft.rfft(y, 512)) ** 2 @ features.mel_matrix().T
    assert np.allclose(mel_energies(x)[0], want), "HINT: pre-emphasis by hand: 0.03, -1 - 0.97, +0.97."


def test_dither_level_and_replay():
    silent = np.zeros(16000)
    a = mel_energies(silent, 1.0, np.random.default_rng(1)).mean(axis=0)
    b = mel_energies(np.random.default_rng(2).standard_normal(160000)).mean(axis=0)
    assert np.allclose(a / b, 1, atol=0.35), "HINT: the dither constant is the RMS of the added noise."
    same = [mel_energies(NOISE, 0.1, np.random.default_rng(5)) for _ in range(2)]
    assert np.array_equal(*same), "HINT: all randomness comes from the rng argument."
    draws = np.random.default_rng(1).standard_normal(2 * WIN)
    got = mel_energies(silent, 1.0, np.random.default_rng(1))[1]
    assert np.allclose(got, mel_energies(draws[WIN:])[0]), \
        "HINT: overlapping frames do not share noise. The draw has shape [frames, WIN]."


def test_same_noise_level_gives_same_features_up_to_an_offset():
    x = 0.05 * NOISE
    f, _ = log_mel(x, port_dither(1.0, 32768, 1), np.random.default_rng(3))
    i, _ = log_mel(x * 32768, 1.0, np.random.default_rng(3))
    assert np.allclose(i - f, 2 * np.log(32768)), "HINT: natural log of a power ratio of 32768^2."


def test_floor_count():
    x = np.concatenate([np.zeros(4000), 0.1 * NOISE])
    feats, floored = log_mel(x)
    assert feats.min() == pytest.approx(np.log(FLOOR)), "HINT: floor the energy, then take the log."
    assert floored == 1 + (4000 - WIN) // HOP, "HINT: count frames, not mel bins, and only those below FLOOR."
    assert np.isfinite(feats).all(), "HINT: no log of zero."


def test_frame_level():
    assert frame_dbfs(tone(1000, 16000, 0.5))[3] == pytest.approx(-3.01, abs=0.01), "HINT: RMS, not peak."
    assert frame_dbfs(np.full(800, 32768.0), 32768)[0] == pytest.approx(0), "HINT: divide by full_scale."
    assert frame_dbfs(np.zeros(800))[0] == -200, "HINT: silence has a defined value."


def test_difference_table():
    a, b = np.zeros((4, 2)), np.array([[3, 4], [0, 0], [6, 8], [1, 0]], dtype=float)
    rows = difference_by_level(a, b, np.array([-90, -80, -80, -20]), [-100, -80, -60, -40, 0])
    assert [r["frames"] for r in rows] == [1, 2, 0, 1], "HINT: the lower edge belongs to the bin."
    assert [r["l2"] for r in rows] == [5, 5, None, 1], "HINT: norm over mel bins, then mean over frames."
