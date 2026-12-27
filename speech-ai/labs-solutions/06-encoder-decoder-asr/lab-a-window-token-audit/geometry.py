"""Reference: window geometry (Lesson 6.1). You write this file.

Work in samples as integers. Seconds as floats are only for input and display.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 30 * SAMPLE_RATE
HOP = 160                    # samples per mel frame
CONV_STRIDE = 2              # mel frames per encoder position


@dataclass(frozen=True)
class Window:
    start: int               # first sample of the window in the file
    real_samples: int        # samples of audio in it, 1..WINDOW_SAMPLES
    real_positions: int      # encoder positions that touch at least one real sample
    padding_fraction: float  # share of the window's samples that is padding


def pad_or_trim(samples: np.ndarray) -> np.ndarray:
    """Exactly WINDOW_SAMPLES samples: zeros added at the end, or the tail cut off."""
    out = np.zeros(WINDOW_SAMPLES, dtype=samples.dtype)
    n = min(len(samples), WINDOW_SAMPLES)
    out[:n] = samples[:n]
    return out


def plan_windows(n_samples: int) -> list[Window]:
    """Back-to-back windows that cover a file. An empty file needs no window.

    A partly filled encoder position counts as real, so round up.
    """
    windows = []
    for start in range(0, n_samples, WINDOW_SAMPLES):
        real = min(n_samples - start, WINDOW_SAMPLES)
        per_position = HOP * CONV_STRIDE
        windows.append(Window(start, real, -(-real // per_position), 1 - real / WINDOW_SAMPLES))
    return windows


def check_features(mel: np.ndarray, n_mels: int) -> None:
    """Raise ValueError unless mel has the shape the checkpoint expects for one window.

    The message must contain both the expected and the actual shape. Never repair the
    input: a repaired input hides the fault.
    """
    expected = (n_mels, WINDOW_SAMPLES // HOP)
    if mel.shape != expected:
        raise ValueError(f"expected mel shape {expected}, got {mel.shape}")
