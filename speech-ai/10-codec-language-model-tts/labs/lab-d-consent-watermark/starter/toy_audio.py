"""Provided. Seeded synthetic audio at 16 kHz, and the edit suite. No recordings, no real voices.

Slices of unwatermarked sound, each a different kind of input for a detector:
  vowels    pulse train with a moving pitch through three formant filters, with pauses
  whisper   noise through the same filters
  hum       vowels over a steady mains-like hum (50 Hz and harmonics)
  tones     a steady chord, like hold music
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.signal import butter, lfilter, resample_poly, sosfilt

SR = 16000
SLICES = ("vowels", "whisper", "hum", "tones")


def _formants(source, rng):
    out, size = np.zeros_like(source), int(0.25 * SR)
    for start in range(0, len(source), size):
        piece = source[start:start + size]
        for low, high, width in ((300, 800, 90), (900, 2200, 120), (2300, 3300, 180)):
            f, r = rng.uniform(low, high), np.exp(-np.pi * width / SR)
            out[start:start + size] += lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], piece)
    return out


def make_clip(kind: str, seconds: float, seed: int) -> np.ndarray:
    """One clip with RMS 0.1."""
    rng, n = np.random.default_rng((SLICES.index(kind), seed)), int(seconds * SR)
    t = np.arange(n) / SR
    if kind == "tones":
        x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in rng.uniform(200, 3000, 4))
        x = x + 0.01 * rng.standard_normal(n)
    else:
        pitch = rng.uniform(90, 220) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.3, 1) * t + rng.uniform(0, 6)))
        phase = np.cumsum(pitch) / SR
        pulses = np.diff(np.floor(phase), prepend=0.0)
        source = rng.standard_normal(n) if kind == "whisper" else 12 * pulses + 0.1 * rng.standard_normal(n)
        x = _formants(source, rng)
        x = x / np.sqrt(np.mean(x * x)) * np.clip(1.5 + 2 * np.sin(2 * np.pi * rng.uniform(1, 2) * t), 0.02, 1)
        if kind == "hum":
            x = x + sum(np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6)) / k for k in range(1, 40))
    return 0.1 * x / np.sqrt(np.mean(x * x))


def _rms(x):
    return np.sqrt(np.mean(x * x))


def highpass(x, hz):
    return sosfilt(butter(4, hz, "highpass", fs=SR, output="sos"), x)


def lowpass(x, hz):
    return sosfilt(butter(4, hz, "lowpass", fs=SR, output="sos"), x)


def white_noise(x, snr_db, seed=0):
    return x + _rms(x) * 10 ** (-snr_db / 20) * np.random.default_rng((99, seed)).standard_normal(len(x))


def speed(x, factor):
    """Play faster by `factor` (pitch moves too)."""
    return np.interp(np.arange(0, len(x) - 1, factor), np.arange(len(x)), x)


def resample_24k(x):
    return resample_poly(resample_poly(x, 3, 2), 2, 3)[:len(x)]


def transform_codec(x, keep):
    """Toy lossy codec: per 20 ms block keep the `keep` share of DCT coefficients with most energy."""
    n = 320
    blocks = np.pad(x, (0, -len(x) % n)).reshape(-1, n)
    c = dct(blocks, norm="ortho")
    small = np.abs(c) < np.quantile(np.abs(c), 1 - keep, axis=1, keepdims=True)
    return idct(np.where(small, 0, c), norm="ortho").reshape(-1)[:len(x)]


EDITS = {
    "none": lambda x: x,
    "gain -12 dB": lambda x: 0.25 * x,
    "highpass 500 Hz": lambda x: highpass(x, 500),
    "highpass 3 kHz": lambda x: highpass(x, 3000),
    "lowpass 3 kHz": lambda x: lowpass(x, 3000),
    "white noise 20 dB": lambda x: white_noise(x, 20),
    "white noise 10 dB": lambda x: white_noise(x, 10),
    "speed 1.02": lambda x: speed(x, 1.02),
    "resample 16-24-16": resample_24k,
    "codec keeps 20%": lambda x: transform_codec(x, 0.20),
    "codec keeps 5%": lambda x: transform_codec(x, 0.05),
}
