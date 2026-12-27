"""Provided. Two ways to turn the same predicted frames into a waveform. Both are toys.

time_domain   a phase-continuous oscillator at the output rate plus shaped noise. It stands in for a
              generator with a periodic bias. The pitch comes from the predicted f0.
fourier       the predicted magnitude of every bin plus an ESTIMATED phase (random start, then a few
              rounds of consistency projection), through your inverse_stft. No f0 is used. It stands
              in for a head whose magnitude is good and whose phase is weak.
"""
from __future__ import annotations

import numpy as np

from contract import stft_power1
from fourier_head import inverse_stft, split_head


def _trim(c):
    return "center" if c.padding == "center" else "same"


def _spectrum(x, c):
    pad = (c.n_fft - c.hop) // 2 if c.padding == "manual" else c.n_fft // 2
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(c.n_fft) / c.n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, pad, mode="reflect"), c.n_fft)[::c.hop]
    return np.fft.rfft(frames * w, axis=1).T


def fourier(prediction, c, rounds: int = 6, seed: int = 0) -> np.ndarray:
    log_mag, _, _ = prediction
    phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, log_mag.T.shape)
    for _ in range(rounds + 1):
        mag, angle = split_head(np.concatenate([log_mag.T, phase]), clip=1e3)
        x = inverse_stft(mag, angle, c.hop, _trim(c))
        phase = np.angle(_spectrum(x, c))
    return x


def time_domain(prediction, c, seed: int = 0) -> np.ndarray:
    log_mag, f0, voiced = prediction
    frames, bins = log_mag.shape
    n = c.hop * (frames - (c.padding == "center"))
    centres = np.arange(frames) * c.hop + (c.hop // 2 if c.padding == "manual" else 0)
    at, on = np.arange(n), (voiced > 0.5).astype(float)
    phase = 2 * np.pi * np.cumsum(np.interp(at, centres, f0)) / c.sample_rate
    x = np.zeros(n)
    for h in range(1, int(c.sample_rate / 2 / f0.min()) + 1):
        where = h * f0 * c.n_fft / c.sample_rate                    # fractional bin of this harmonic
        i = np.clip(where.round().astype(int), 0, bins - 1)
        amp = np.exp(log_mag[np.arange(frames), i]) * on * (where < bins - 2) * 4 / c.n_fft
        if amp.max() > 1e-4:
            x += np.interp(at, centres, amp) * np.sin(h * phase + h * h * 0.7)
    noise = np.random.default_rng(seed).uniform(-np.pi, np.pi, log_mag.T.shape)
    return x + inverse_stft(np.exp(log_mag.T) * (1 - on), noise, c.hop, _trim(c))


HEADS = {"time-domain": time_domain, "Fourier": fourier}
