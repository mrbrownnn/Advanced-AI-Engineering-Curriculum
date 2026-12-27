"""Reference: windows, padding, frame counts and the power spectrogram (Lessons 2.1-2.2)."""
from __future__ import annotations

import numpy as np


def window(n, kind):
    k = np.arange(n)
    if kind == "hann_periodic":
        return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)
    symmetric = 0.5 - 0.5 * np.cos(2 * np.pi * k / (n - 1))
    if kind == "hann_symmetric":
        return symmetric
    if kind == "povey":
        return symmetric ** 0.85
    raise ValueError(kind)


def frame_count(length, n_fft, hop, framing):
    if framing == "center":
        return 1 + length // hop
    return 0 if length < n_fft else 1 + (length - n_fft) // hop


def frame_centers(n_frames, n_fft, hop, framing):
    return np.arange(n_frames) * hop + (0 if framing == "center" else n_fft // 2)


def edge_frames(length, n_fft, hop):
    half = n_fft // 2
    return [t for t in range(frame_count(length, n_fft, hop, "center"))
            if t * hop < half or t * hop + half > length]


def pad(x, n_fft, mode):
    half = n_fft // 2
    if mode == "zeros":
        return np.concatenate([np.zeros(half), x, np.zeros(half)])
    if len(x) <= half:
        raise ValueError(f"reflect padding needs more than {half} samples, got {len(x)}")
    return np.concatenate([x[half:0:-1], x, x[-2:-half - 2:-1]])


def power_spectrogram(x, win, hop, framing="center", pad_mode="reflect", fft_size=None):
    n = len(win)
    count = frame_count(len(x), n, hop, framing)
    signal = pad(x, n, pad_mode) if framing == "center" else x
    frames = np.stack([signal[t * hop:t * hop + n] for t in range(count)]) if count else np.zeros((0, n))
    return np.abs(np.fft.rfft(frames * win, fft_size or n, axis=1).T) ** 2


def split_diff(a, b, edges):
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    per_frame = np.abs(a - b).max(axis=0)
    edge = np.zeros(len(per_frame), bool)
    edge[list(edges)] = True
    return {"edge": float(per_frame[edge].max(initial=0)), "interior": float(per_frame[~edge].max(initial=0)),
            "changed": np.flatnonzero(per_frame > 0).tolist()}
