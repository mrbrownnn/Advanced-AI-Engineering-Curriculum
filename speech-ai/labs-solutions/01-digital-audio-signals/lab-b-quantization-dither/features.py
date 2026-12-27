"""A small Kaldi-style log-mel extractor with feature dither (Lesson 1.2). You write the TODOs.

It follows the order of operations of a Kaldi front end: dither, DC removal, pre-emphasis,
window, power spectrum, mel sum, floor, log. It is a teaching copy, not Kaldi or torchaudio.
Natural logarithms. The extractor never asks which scale its input has. That is the point.
"""
from __future__ import annotations

import numpy as np

FS, WIN, HOP, NFFT, MELS = 16000, 400, 160, 512, 24
FLOOR = float(np.finfo(np.float32).eps)         # smallest mel energy that reaches the log
WINDOW = np.hanning(WIN) ** 0.85


def mel_matrix() -> np.ndarray:
    """Triangular filters [MELS, NFFT // 2 + 1] from 20 Hz to 8 kHz. Provided."""
    mel = lambda f: 1127 * np.log(1 + np.asarray(f) / 700)
    pts = np.linspace(mel(20), mel(FS / 2), MELS + 2)
    m = mel(np.fft.rfftfreq(NFFT, 1 / FS))
    up = (m - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    down = (pts[2:, None] - m) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


def frames(x: np.ndarray) -> np.ndarray:
    """Overlapping frames [frames, WIN]; the tail that does not fill a frame is dropped. Provided."""
    return np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]


def port_dither(constant: float, from_full_scale: float, to_full_scale: float) -> float:
    """The dither constant that gives the same noise level in dBFS after a change of scale.

    int16-valued samples have full scale 32768; floats in [-1, 1) have full scale 1.
    """
    return constant * to_full_scale / from_full_scale


def mel_energies(x: np.ndarray, dither: float = 0.0, rng=None) -> np.ndarray:
    """Mel energies [frames, MELS], before the floor and the log.

    1. Add dither * N(0, 1) to every sample of every frame: a fresh draw of shape
       [frames, WIN] from rng.standard_normal. Draw nothing if dither is 0.
    2. Subtract each frame's mean.
    3. Pre-emphasis inside the frame: y[t] = x[t] - 0.97 x[t-1], and y[0] = 0.03 x[0].
       (WINDOW starts at 0, so y[0] has no effect with this window.)
    4. Multiply by WINDOW, zero-pad to NFFT, take |FFT|^2, apply mel_matrix().
    """
    y = frames(np.asarray(x, dtype=float))
    if dither:
        y = y + dither * rng.standard_normal(y.shape)
    y = y - y.mean(axis=1, keepdims=True)
    y = np.concatenate([0.03 * y[:, :1], y[:, 1:] - 0.97 * y[:, :-1]], axis=1)
    return np.abs(np.fft.rfft(y * WINDOW, NFFT)) ** 2 @ mel_matrix().T


def log_mel(x: np.ndarray, dither: float = 0.0, rng=None) -> tuple[np.ndarray, int]:
    """(natural log of the floored mel energies, number of frames with at least one floored bin)."""
    e = mel_energies(x, dither, rng)
    return np.log(np.maximum(e, FLOOR)), int((e < FLOOR).any(axis=1).sum())


def frame_dbfs(x: np.ndarray, full_scale: float = 1.0) -> np.ndarray:
    """RMS of each frame of the clean input, in dB relative to full_scale. Silence gives -200."""
    r = np.sqrt(np.mean(frames(np.asarray(x, dtype=float)) ** 2, axis=1)) / full_scale
    return 20 * np.log10(np.maximum(r, 1e-10))


def difference_by_level(a: np.ndarray, b: np.ndarray, level_db: np.ndarray, edges) -> list[dict]:
    """Per level bin [edges[i], edges[i+1]): its bounds, frame count, and mean L2 distance.

    The distance of one frame is the L2 norm of a - b over the mel axis. Rows have the keys
    "low", "high", "frames", "l2". An empty bin has l2 = None.
    """
    dist = np.linalg.norm(a - b, axis=1)
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        inside = (level_db >= lo) & (level_db < hi)
        rows.append({"low": float(lo), "high": float(hi), "frames": int(inside.sum()),
                     "l2": float(dist[inside].mean()) if inside.any() else None})
    return rows
