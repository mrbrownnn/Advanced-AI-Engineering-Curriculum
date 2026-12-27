"""Provided. The twelve-field mel contract, the three contracts of Lesson 9.5, and the STFT.

The presets restate the table in Lesson 9.5. librosa and torchaudio are not used: "slaney" and "htk"
name the conventions that the lesson traces to those libraries.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class MelContract:
    sample_rate: int = 22050            # Hz
    n_fft: int = 1024
    hop: int = 256                      # samples
    window: tuple = ("hann", 1024)      # type, length; periodic; centred inside n_fft
    padding: str = "manual"             # "manual" = reflect (n_fft - hop) / 2, "center" = reflect n_fft / 2
    n_mels: int = 80
    f_min: float = 0.0                  # Hz
    f_max: float | None = 8000.0        # Hz; None means sample_rate / 2
    scale: str = "slaney"               # "slaney" or "htk"
    norm: str | None = "slaney"         # "slaney" (area) or None (peak 1)
    power: float = 1.0                  # 1 = magnitude, 2 = power
    log_floor: float = 1e-5             # natural log of max(value, log_floor)


HIFIGAN_V1 = MelContract()
BIGVGAN_V2 = replace(HIFIGAN_V1, f_max=None)
VOCOS = MelContract(sample_rate=24000, padding="center", n_mels=100, f_max=None, scale="htk", norm=None,
                    log_floor=1e-7)


def stft_power1(x: np.ndarray, c: MelContract) -> np.ndarray:
    """|STFT| as [n_fft / 2 + 1, frames]."""
    pad = (c.n_fft - c.hop) // 2 if c.padding == "manual" else c.n_fft // 2
    x = np.pad(np.asarray(x, float), pad, mode="reflect")
    kind, length = c.window
    phase = 2 * np.pi * np.arange(length) / length
    a = {"hann": 0.5, "hamming": 0.54}[kind]
    w = np.zeros(c.n_fft)
    left = (c.n_fft - length) // 2
    w[left:left + length] = a - (1 - a) * np.cos(phase)
    frames = np.lib.stride_tricks.sliding_window_view(x, c.n_fft)[::c.hop]
    return np.abs(np.fft.rfft(frames * w, axis=1)).T
