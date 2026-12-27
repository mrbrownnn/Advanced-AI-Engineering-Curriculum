"""Synthetic audio for Speech Module 01 labs. Provided; not part of any exercise.

Everything here is generated from seeded parameters. No recording is used, and a
"speaker" is only a pitch, a formant scale, and a spectral tilt.
Waveforms are float64 with full scale at 1.0, shape [samples], unless a function says otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

VOWELS = {"a": (750, 1250, 2550), "i": (300, 2250, 3000), "u": (330, 850, 2300), "e": (500, 1800, 2500)}
FRICATIVES = {"s": (4600, 7600), "S": (2400, 5200), "f": (1200, 7600)}   # noise bands, Hz
FRICATIVE_LEVEL = {"s": 0.35, "S": 0.35, "f": 0.12}                         # RMS relative to a vowel


def db(ratio) -> float:
    """20 log10 of an amplitude ratio; -inf for zero."""
    with np.errstate(divide="ignore"):
        return float(20 * np.log10(ratio))


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def tone(freq: float, fs: float, seconds: float, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(round(seconds * fs)) / fs + phase)


@dataclass(frozen=True)
class Speaker:
    f0: float
    formant_scale: float
    tilt: float         # harmonic amplitude falls as 1 / k**tilt


def random_speaker(rng) -> Speaker:
    return Speaker(float(rng.uniform(95, 230)), float(rng.uniform(0.94, 1.06)), float(rng.uniform(0.7, 1.1)))


def _vowel(name, n, fs, spk, rng):
    t = np.arange(n) / fs
    f0 = spk.f0 * (1 + 0.03 * np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 6.28)))
    phase = 2 * np.pi * np.cumsum(f0) / fs
    out = np.zeros(n)
    for k in range(1, int(min(fs / 2, 7800) / (1.03 * spk.f0))):
        f = k * spk.f0
        gain = sum(1 / np.sqrt(1 + ((f - c * spk.formant_scale) / (60 + 0.05 * c)) ** 2)
                   for c in VOWELS[name])
        out += gain / k ** spk.tilt * np.sin(k * phase)
    return out / rms(out)


def _fricative(name, n, fs, rng):
    lo, hi = FRICATIVES[name]
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    out = np.fft.irfft(spec, n)
    return FRICATIVE_LEVEL[name] * out / rms(out)


def utterance(rng, fs: int = 16000, syllables: int = 6, level_db: float = -26.0, noise_db: float = -66.0,
              speaker: Speaker | None = None):
    """A formant-like utterance of fricative+vowel syllables between two short pauses.

    fs must be at least 16000: for narrowband audio, resample a 16 kHz clip.
    Returns (x, labels). labels is a list of (symbol, start_s, end_s). level_db is the RMS
    of the whole clip in dBFS. noise_db is white microphone noise over the full band.
    """
    if fs < 16000:
        raise ValueError("generate at 16 kHz or more, then resample")
    spk = speaker or random_speaker(rng)
    parts, labels, at = [], [], 0.0

    def add(sym, y):
        nonlocal at
        ramp = min(len(y) // 4, round(0.01 * fs))
        if sym != "_":
            w = np.ones(len(y))
            w[:ramp] = np.linspace(0, 1, ramp)
            w[-ramp:] = np.linspace(1, 0, ramp)
            y = y * w
            labels.append((sym, at, at + len(y) / fs))
        parts.append(y)
        at += len(y) / fs

    add("_", np.zeros(round(0.15 * fs)))
    for _ in range(syllables):
        c, v = rng.choice(list(FRICATIVES)), rng.choice(list(VOWELS))
        add(str(c), _fricative(c, round(rng.uniform(0.09, 0.14) * fs), fs, rng))
        add(str(v), _vowel(v, round(rng.uniform(0.12, 0.2) * fs), fs, spk, rng))
        add("_", np.zeros(round(rng.uniform(0.05, 0.09) * fs)))
    add("_", np.zeros(round(0.15 * fs)))
    x = np.concatenate(parts)
    x *= 10 ** (level_db / 20) / rms(x)
    return x + 10 ** (noise_db / 20) * rng.standard_normal(len(x)), labels


def to_int16(x) -> np.ndarray:
    """Round and saturate, no dither."""
    return np.clip(np.round(np.asarray(x) * 32768), -32768, 32767).astype(np.int16)


def lowpass(x, fs: float, cutoff: float, taps: int = 255) -> np.ndarray:
    """Zero-delay linear-phase low-pass, about 80 dB of stop-band attenuation."""
    return signal.fftconvolve(x, signal.firwin(taps, cutoff, window=("kaiser", 8.0), fs=fs), mode="same")
