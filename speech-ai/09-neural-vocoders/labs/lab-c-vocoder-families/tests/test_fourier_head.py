"""The Fourier head: split, inverse, overlap-add check, Snake."""
import numpy as np
import pytest

from contract import HIFIGAN_V1, stft_power1
from fourier_head import inverse_stft, snake, split_head, values_per_second

RNG = np.random.default_rng(0)


def analyse(x, n_fft, hop, pad):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    x = np.pad(x, pad, mode="reflect")
    return np.array([np.fft.rfft(w * x[i:i + n_fft]) for i in range(0, len(x) - n_fft + 1, hop)]).T


def test_split_head():
    raw = np.zeros((1026, 3))
    raw[0], raw[1], raw[513], raw[1025] = 10.0, np.log(3), 9.0, -1.0
    mag, phase = split_head(raw)
    assert mag.shape == phase.shape == (513, 3)
    assert mag[:3, 0] == pytest.approx([100, 3, 1]), "HINT: limit the magnitude after the exponential, not before."
    assert (phase[0, 0], phase[-1, 0]) == (9.0, -1.0), "HINT: only the magnitude is limited."


@pytest.mark.parametrize("n_fft, hop, trim", [(1024, 256, "same"), (1024, 256, "center"), (512, 128, "same"),
                                              (512, 200, "center")])
def test_round_trip_with_the_true_phase(n_fft, hop, trim):
    pad = n_fft // 2 if trim == "center" else (n_fft - hop) // 2
    x = RNG.standard_normal(hop * 20)
    spec = analyse(x, n_fft, hop, pad)
    y = inverse_stft(np.abs(spec), np.angle(spec), hop, trim)
    assert len(y) == hop * (spec.shape[1] - (trim == "center")), "HINT: Lab A, inverse-STFT length."
    n = min(len(x), len(y))
    assert np.abs(y - x[:n])[: n].max() < 1e-8, "HINT: divide by the summed squared window, not by a constant."


def test_wrong_phase_keeps_the_input_magnitude_but_not_the_output_magnitude():
    x = np.sin(2 * np.pi * 220 * np.arange(8192) / 22050)
    mag = stft_power1(x, HIFIGAN_V1)
    y = inverse_stft(mag, RNG.uniform(-3, 3, mag.shape), 256, "same")
    assert stft_power1(y, HIFIGAN_V1).max() < 0.95 * mag.max(), "HINT: frames with unrelated phases cancel."


def test_overlap_add_needs_a_nonzero_envelope():
    with pytest.raises(ValueError):
        inverse_stft(np.ones((513, 6)), np.zeros((513, 6)), 1024, "same")


def test_values_per_second():
    assert values_per_second(1024, 256, 24000) == 96187.5 and values_per_second(512, 128, 16000) == 64250, \
        "HINT: n_fft + 2 values per frame."


def test_snake():
    x = np.linspace(-3, 3, 7)
    assert snake(x, 2.0) == pytest.approx(x + np.sin(2 * x) ** 2 / 2), "HINT: the square is on the sine."
    assert snake(x, 2.0, 5.0) == pytest.approx(x + np.sin(2 * x) ** 2 / 5), "HINT: beta replaces only the divisor."
