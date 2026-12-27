"""Synthetic files, a converter, and the faults of §06 LAB D. Provided; read it, do not edit it.

A Clip is what an ingestion job hands to the guard: the mono array that the model would see,
the rate the job claims, and two facts from the container header.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal

from signals import to_int16, utterance

FS = 16000


@dataclass(frozen=True)
class Clip:
    x: np.ndarray               # float samples; full scale should be 1.0
    rate: int                   # rate the job claims for x
    header_seconds: float       # duration in the container header
    labels: tuple = ()          # (symbol, start_s, end_s)


def convert(x, fin: int, fout: int, rolloff: float = 0.95, zeros: int = 16) -> np.ndarray:
    """Kaiser-windowed sinc rate conversion with no delay; ceil(len(x) * fout / fin) samples.

    (rolloff, zeros) stand for a library version: 0.95, 16 is "1.0" and 0.90, 12 is "1.1".
    """
    g = math.gcd(fin, fout)
    up, down = fout // g, fin // g
    m = max(up, down)
    return signal.resample_poly(x, up, down, window=signal.firwin(2 * zeros * m + 1, rolloff / m, window=("kaiser", 8.0)))


VERSIONS = {"1.0": (0.95, 16), "1.1": (0.90, 12)}


def store(x) -> np.ndarray:
    """A round trip through 16-bit PCM."""
    return to_int16(x) / 32768


def clean_clip(rng, snr=(15, 50), syllables: int = 6) -> Clip:
    """A conformant clip: 16 kHz, -29 to -23 dBFS, full band, microphone noise `snr` dB below."""
    level = rng.uniform(-29, -23)
    x, labels = utterance(rng, FS, syllables, level, level - rng.uniform(*snr))
    return Clip(store(x), FS, len(x) / FS, tuple(labels))


def toy_codec(x, keep: float = 0.2) -> np.ndarray:
    """A stand-in for a lossy codec, not MP3: keep the largest `keep` of the bins of each frame, in 3 dB steps."""
    _, _, s = signal.stft(x, FS, nperseg=1024)
    mag = np.abs(s)
    mag = np.where(mag >= np.quantile(mag, 1 - keep, axis=0), mag, 0)
    mag = np.where(mag > 0, 2 ** (np.round(2 * np.log2(np.maximum(mag, 1e-12))) / 2), 0)
    return signal.istft(mag * np.exp(1j * np.angle(s)), FS, nperseg=1024)[1][:len(x)]


def _interleaved(c, rng):
    other = c.x + 1e-4 * rng.standard_normal(len(c.x))
    return replace(c, x=store(np.stack([c.x, other], axis=1).reshape(-1)))


FAULTS = {
    # 44.1 kHz samples labelled 16 kHz
    "wrong declared rate": lambda c, rng: replace(c, x=store(convert(c.x, FS, 44100))),
    # int16 values passed on as floats
    "missing /32768": lambda c, rng: replace(c, x=np.round(c.x * 32768)),
    # L, R, L, R read as mono
    "interleaved stereo": _interleaved,
    # (L + R) / 2 with R = -L, plus the independent noise of two channels
    "antiphase downmix": lambda c, rng: replace(c, x=store(5e-4 * rng.standard_normal(len(c.x)))),
    # telephone audio resampled to 16 kHz
    "8 kHz upsampled": lambda c, rng: replace(c, x=store(convert(store(convert(c.x, FS, 8000)), 8000, FS)[:len(c.x)])),
    "lossy round trip": lambda c, rng: replace(c, x=store(toy_codec(c.x))),
    "+12 dB and clipping": lambda c, rng: replace(c, x=store(c.x * 10 ** (12 / 20))),
}
