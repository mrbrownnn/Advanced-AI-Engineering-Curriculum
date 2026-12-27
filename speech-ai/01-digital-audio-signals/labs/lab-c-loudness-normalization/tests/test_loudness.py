"""The hand calculation of Lesson 1.5, then the same meter on waveforms."""
import math

import numpy as np
import pytest

from loudness import (OFFSET, block_mean_squares, gated_loudness, integrated_lufs, loudness_of, rms_dbfs,
                      true_peak_dbtp)
from signals import tone


def z(levels):
    return np.array([10 ** ((v - OFFSET) / 10) for v in levels])


def test_worked_gating():
    blocks = z([-20] * 30 + [-35] * 20 + [-80] * 47)
    assert loudness_of(blocks) == pytest.approx(-25.01, abs=0.005), "HINT: ungated energy mean over all 97 blocks."
    assert loudness_of(blocks[:50]) == pytest.approx(-22.13, abs=0.005), "HINT: average energies, not dB."
    assert gated_loudness(blocks) == pytest.approx(-20.00, abs=0.005), \
        "HINT: write down the relative threshold you used. Lesson 1.5 has -32.13. Which blocks went into it?"
    assert gated_loudness(z([-20] * 30 + [-29] * 20 + [-80] * 47)) == pytest.approx(-21.87, abs=0.005), \
        "HINT: Lesson 1.5 guided practice (a)."


def test_gate_edge_cases():
    assert gated_loudness(z([-80] * 10)) == -math.inf == gated_loudness(np.zeros(5)), "HINT: nothing survives."
    assert gated_loudness(z([-69] * 4 + [-90] * 90)) == pytest.approx(-69), "HINT: the absolute gate is at -70."
    rng = np.random.default_rng(0)
    b = z(rng.uniform(-40, -20, 50))
    assert gated_loudness(rng.permutation(b)) == pytest.approx(gated_loudness(b)), "HINT: order must not matter."
    assert gated_loudness(b * 10) == pytest.approx(gated_loudness(b) + 10), "HINT: the relative gate moves with level."


def test_block_layout():
    assert len(block_mean_squares(np.ones(160000), 16000)) == 97, "HINT: (10 - 0.4) / 0.1 + 1."
    assert len(block_mean_squares(np.ones(6400), 16000)) == 1 and len(block_mean_squares(np.ones(7999), 16000)) == 1, \
        "HINT: only full blocks."
    x = np.zeros(16000)
    x[1600:3200] = 2.0
    assert np.allclose(block_mean_squares(x, 16000)[:3], [1, 1, 0]), "HINT: mean of squares over 400 ms, hop 100 ms."


@pytest.mark.parametrize("fs, kind", [(48000, "designed"), (48000, "table"), (16000, "designed"), (44100, "designed")])
def test_full_scale_997_hz(fs, kind):
    got = integrated_lufs(tone(997, fs, 3.0), fs, kind)
    assert got == pytest.approx(-3.01, abs=0.1), f"{got:.2f}. HINT: the constant cancels the filter gain at 997 Hz."
    low = integrated_lufs(tone(20, fs, 3.0), fs, kind)
    assert low < -12, "HINT: K-weighting suppresses rumble. Are both filters applied?"


def test_loudness_ignores_pauses_and_rms_does_not():
    speech = tone(997, 16000, 3.0, 0.1)
    padded = np.concatenate([speech, np.zeros(3 * 16000)])
    assert integrated_lufs(padded, 16000) == pytest.approx(integrated_lufs(speech, 16000), abs=0.5), "HINT: gates."
    assert rms_dbfs(padded) == pytest.approx(rms_dbfs(speech) - 3.01, abs=0.01), "HINT: RMS has no gate."
    assert rms_dbfs(np.zeros(10)) == -math.inf, "HINT: silence has no level."


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        integrated_lufs(np.zeros(4800), 16000)
    with pytest.raises(TypeError):
        integrated_lufs(np.zeros(16000, dtype=np.int16), 16000)
    assert integrated_lufs(np.zeros(16000), 16000) == -math.inf, "HINT: silence is not an error."


def test_true_peak():
    x = tone(4000, 16000, 0.5, phase=math.pi / 4)
    assert np.abs(x).max() == pytest.approx(math.sqrt(0.5))
    assert true_peak_dbtp(x) == pytest.approx(0, abs=0.4), "HINT: the crest lies between the samples."
    spike = np.zeros(100)
    spike[50] = 1.0
    assert true_peak_dbtp(spike) >= 0, "HINT: never below the sample peak."
    assert true_peak_dbtp(np.zeros(100)) == -math.inf, "HINT: silence has no peak."
