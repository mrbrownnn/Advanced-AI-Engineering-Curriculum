"""Provided. Synthetic 16 kHz audio. Nothing here is recorded speech.

A "word" is a buzz whose two resonances glide between two frequencies. A "speaker" is only
a pitch and a resonance scale. All generators are seeded.
"""
from __future__ import annotations

import numpy as np

SR = 16_000
# word id -> (F1 start, F2 start, F1 end, F2 end) in Hz
WORDS = {1: (300, 2200, 300, 2200), 2: (420, 1950, 420, 1950), 3: (650, 1700, 650, 1700),
         4: (750, 1200, 750, 1200), 5: (520, 900, 520, 900), 6: (330, 800, 330, 800),
         7: (750, 1200, 300, 2200), 8: (300, 2200, 750, 1200), 9: (750, 1200, 330, 800),
         10: (330, 800, 750, 1200)}


def tone(freq: float, n: int, amp: float = 0.1) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(n) / SR)


def noise(n: int, amp: float = 0.05, seed: int = 0) -> np.ndarray:
    return amp * np.random.default_rng(seed).standard_normal(n)


def loud_onset(n: int, seed: int = 0) -> np.ndarray:
    """Noise that starts at full level at sample 0 and decays to quiet in about 30 ms."""
    return noise(n, 0.5, seed) * (0.01 + np.exp(-np.arange(n) / 160))


def glide(params, n: int, pitch: float, scale: float = 1.0) -> np.ndarray:
    """One word: harmonics of `pitch`, weighted by two moving resonances. Peak level about 1."""
    u = np.arange(n) / max(1, n - 1)
    f1, f2 = (scale * ((1 - u) * params[i] + u * params[i + 2]) for i in (0, 1))
    out = np.zeros(n)
    for k in range(1, int(4000 / pitch)):
        f = k * pitch
        gain = 1 / (1 + ((f - f1) / 80) ** 2) + 0.5 / (1 + ((f - f2) / 120) ** 2)
        out += gain * np.sin(2 * np.pi * f * np.arange(n) / SR + k * k)
    fade = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 160)
    return out * fade / np.max(np.abs(out))


def utterance(seed: int, n_words: int = 8, amp: float = 0.1, noise_amp: float = 0.003):
    """Return (audio, spans); spans is a list of (word id, first sample, end sample)."""
    rng = np.random.default_rng((77, seed))
    pitch, scale = rng.uniform(90, 220), rng.uniform(0.92, 1.08)
    parts, spans, at = [np.zeros(rng.integers(300, 1600))], [], 0
    at = len(parts[0])
    for _ in range(n_words):
        w, n, gap = int(rng.integers(1, len(WORDS) + 1)), int(rng.integers(1900, 3500)), int(rng.integers(900, 2000))
        parts += [amp * rng.uniform(0.4, 1.0) * glide(WORDS[w], n, pitch, scale), np.zeros(gap)]
        spans.append((w, at, at + n))
        at += n + gap
    x = np.concatenate(parts)
    return x + noise_amp * rng.standard_normal(len(x)), spans


def add_click(x: np.ndarray, at: int, amp: float = 3.0, seed: int = 0) -> np.ndarray:
    """A 5 ms burst, like a door slam. Float audio, so it may exceed 1."""
    y = x.copy()
    n = min(80, len(y) - at)
    y[at:at + n] += amp * np.random.default_rng(seed).standard_normal(n)
    return y
