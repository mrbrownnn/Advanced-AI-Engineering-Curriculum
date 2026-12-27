"""Frame counts, padding, windows and the spectrogram."""
import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from framing import edge_frames, frame_centers, frame_count, pad, power_spectrogram, split_diff, window
from signals import loud_onset, noise, tone

N, H = 400, 160


def test_windows_at_a_quarter_of_the_frame():
    hint = "HINT: Lesson 2.1 worked example. Which denominator does each window use?"
    assert window(N, "hann_periodic")[100] == pytest.approx(0.5, abs=1e-12), hint
    assert window(N, "povey")[100] == pytest.approx(0.5566, abs=5e-5), hint
    assert window(N, "hann_symmetric")[100] == pytest.approx(0.5020, abs=5e-5), hint
    for periodic, kind in ((True, "hann_periodic"), (False, "hann_symmetric")):
        want = torch.hann_window(N, periodic=periodic, dtype=torch.float64).numpy()
        assert np.allclose(window(N, kind), want, atol=1e-12), f"{kind}. {hint}"


@pytest.mark.parametrize("length,center,snip", [(116_800, 731, 728), (16_000, 101, 98), (480_000, 3001, 2998),
                                                (400, 3, 1), (399, 3, 0), (160, 2, 0)])
def test_counts(length, center, snip):
    assert frame_count(length, N, H, "center") == center, "HINT: center padding adds n_fft samples in total."
    assert frame_count(length, N, H, "snip") == snip, "HINT: only frames that fit entirely are produced."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 3000), st.sampled_from([(400, 160), (200, 80), (64, 64), (128, 50)]))
def test_snip_frames_fit_and_no_more_would(length, shape):
    n, h = shape
    count = frame_count(length, n, h, "snip")
    assert count == 0 or (count - 1) * h + n <= length, "HINT: the last frame runs past the signal."
    assert count * h + n > length, "HINT: one more frame would still have fitted."


def test_edge_frames():
    hint = "HINT: a window that ends exactly at the last sample reads no padding."
    assert edge_frames(116_800, N, H) == [0, 1, 729, 730], hint
    assert edge_frames(16_000, N, H) == [0, 1, 99, 100], hint
    assert edge_frames(160 * 10 + 40, N, H) == [0, 1, 10], hint
    assert edge_frames(300, N, H) == [0, 1], hint


@settings(max_examples=40, deadline=None)
@given(st.integers(250, 2500), st.sampled_from([(400, 160), (400, 80), (200, 200)]))
def test_edge_frames_are_the_frames_that_see_padding(length, shape):
    n, h = shape
    marks = np.concatenate([np.ones(n // 2), np.zeros(length), np.ones(n // 2)])
    seen = [t for t in range(1 + length // h) if marks[t * h:t * h + n].any()]
    assert edge_frames(length, n, h) == seen, "HINT: list the original samples that frame t covers."


def test_padding():
    x = np.arange(1.0, 7.0)
    assert pad(x, 4, "reflect").tolist() == [3, 2, 1, 2, 3, 4, 5, 6, 5, 4], "HINT: the end sample is not repeated."
    assert pad(x, 4, "zeros").tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 0, 0]
    assert len(pad(np.ones(3), 4, "reflect")) == 7
    with pytest.raises(ValueError):
        pad(np.ones(2), 4, "reflect")


def test_grid_offset():
    a, b = frame_centers(5, N, H, "center"), frame_centers(5, N, H, "snip")
    assert a.tolist() == [0, 160, 320, 480, 640], "HINT: padding by n_fft/2 puts frame t on sample t*hop."
    assert (b - a == 200).all(), "HINT: an unpadded frame 0 starts at sample 0. Where is its middle?"


@pytest.mark.parametrize("mode,torch_mode", [("reflect", "reflect"), ("zeros", "constant")])
def test_matches_torch_stft(mode, torch_mode):
    x = noise(5000, seed=3)
    w = window(N, "hann_periodic")
    want = torch.stft(torch.from_numpy(x), N, H, window=torch.from_numpy(w), center=True,
                      pad_mode=torch_mode, return_complex=True).abs().numpy() ** 2
    got = power_spectrogram(x, w, H, "center", mode)
    assert got.shape == want.shape == (201, 32), "HINT: rows are frequency bins, columns are frames."
    assert np.allclose(got, want, rtol=1e-9, atol=1e-9), "HINT: magnitude or power? And is the window applied?"


def test_tone_lands_in_its_bin_and_padding_the_fft_only_interpolates():
    x, w = tone(1000, 4000), window(N, "hann_periodic")
    assert set(power_spectrogram(x, w, H, "snip").argmax(axis=0)) == {25}, "HINT: bin k sits at k*fs/N."
    long = power_spectrogram(x, w, H, "snip", fft_size=512)
    assert long.shape == (257, 23), "HINT: the frame length stays 400; only the FFT grows."
    assert set(long.argmax(axis=0)) == {32}
    assert power_spectrogram(x[:300], w, H, "snip").shape == (201, 0), "HINT: no frame fits."


def test_split_diff():
    a = np.zeros((3, 6))
    b = a.copy()
    b[1, 0], b[2, 3] = -5, 0.5
    assert split_diff(a, b, [0, 5]) == {"edge": 5.0, "interior": 0.5, "changed": [0, 3]}, \
        "HINT: absolute difference, one number per region."
    assert split_diff(a, a, []) == {"edge": 0.0, "interior": 0.0, "changed": []}
    with pytest.raises(ValueError):
        split_diff(a, a[:, :5], [0])


def test_pad_mode_changes_only_edge_frames():
    x, w = loud_onset(4000), window(N, "hann_periodic")
    d = split_diff(power_spectrogram(x, w, H, pad_mode="zeros"), power_spectrogram(x, w, H, pad_mode="reflect"),
                   edge_frames(len(x), N, H))
    assert d["interior"] == 0 and d["edge"] > 0, "HINT: the two pads share every original sample."
