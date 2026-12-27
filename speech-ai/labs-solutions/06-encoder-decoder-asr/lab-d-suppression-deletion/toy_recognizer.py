"""Provided. Synthetic clips and a small recognizer that can hallucinate. NOT Whisper.

The recognizer spots phrases. Each phrase is a string of vowels of 0.12 s. A linear frame
classifier, trained here on synthetic vowels, gives acoustic evidence. A phrase is written
when

    evidence + prior(phrase) > null_score

The prior plays the decoder's language model: frequent phrases need less evidence. The null
score plays the "write nothing" option. Nothing tells the recognizer to hallucinate: any
invented text comes from real log-mel features of synthetic noise that score above the line.
The priors and the null score are invented numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SR, HOP, N_FFT, N_MELS, VOWEL = 16_000, 160, 400, 40, 1_920
VOWELS = [(300, 2300), (450, 1900), (700, 1200), (500, 900), (320, 800), (400, 1500), (620, 1700)]
PHRASES = {"thank you": (2, 5, 0, 4), "bye": (2, 0, 6), "thanks for watching": (2, 6, 3, 5, 0, 4), "yes": (5, 1, 0),
           "no": (3, 4, 0), "okay": (3, 1, 6), "stop": (6, 3, 1), "left": (1, 6, 5), "seven": (1, 5, 3, 0),
           "open": (4, 1, 3, 6), "hello": (1, 3, 0, 2)}
PRIOR = {"thank you": 0.20, "bye": 0.14, "thanks for watching": 0.22, "yes": 0.06, "no": 0.06, "okay": 0.08}
NULL = 0.38      # set on other clips (seeds 91, 92) so that the baseline often hallucinates
NOISE_TYPES = ("silence", "room tone", "music", "noise")


@dataclass(frozen=True)
class Clip:
    audio: np.ndarray
    kind: str                # a noise type, or short / repeated / quiet / long
    reference: str = ""


@dataclass(frozen=True)
class Emission:
    text: str
    start: float
    end: float
    prob: float


def _level(x, db):
    return x * 10 ** (db / 20) / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _vowels(ids, pitch, rng, tract=1.0):
    t, out = np.arange(VOWEL) / SR, []
    for v in ids:
        f0 = pitch * rng.uniform(0.94, 1.06)
        f = f0 * np.arange(1, int(4000 / f0) + 1)
        amp = sum(a * np.exp(-0.5 * ((f - c * tract * rng.uniform(0.96, 1.04)) / 140) ** 2)
                  for a, c in zip((1.0, 0.7), VOWELS[v])) + 0.01
        out.append((amp[:, None] * np.sin(2 * np.pi * f[:, None] * t)).sum(0))
    return np.concatenate(out)


def _colored(n, slope, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 50)
    return np.fft.irfft(spec * f ** slope, n)


def non_speech(kind: str, rng, seconds: float = 4.0) -> Clip:
    n = int(seconds * SR)
    if kind == "silence":
        x = _level(rng.standard_normal(n), -75)
    elif kind == "room tone":
        x = _level(_colored(n, rng.uniform(-1.2, -0.5), rng), rng.uniform(-55, -40))
    elif kind == "noise":                                   # bursts of colored noise
        env = np.repeat(rng.random(int(seconds * 5)) ** 2 + 0.02, SR // 5)[:n]
        x = _level(_colored(n, rng.uniform(-1.8, 0.3), rng) * env, rng.uniform(-35, -18))
    else:                                                   # chords of 0.5 s, each note with harmonics
        t, parts, rolloff = np.arange(SR // 2) / SR, [], rng.uniform(0.6, 3.0)
        for _ in range(int(seconds * 2)):
            root = 110 * 2 ** (rng.integers(0, 24) / 12)
            notes = [root * 2 ** (k / 12) for k in (0, rng.choice([3, 4]), 7)]
            parts.append(sum(np.sin(2 * np.pi * f * h * t) / h ** rolloff for f in notes for h in range(1, 9)))
        x = _level(np.concatenate(parts), rng.uniform(-30, -15))
        x = x + _level(_colored(n, -0.5, rng), rng.uniform(-60, -15))       # music under noise, as on a phone line
    return Clip(x + _level(rng.standard_normal(n), -75), kind)


def speech(phrases: list[str], kind: str, rng, speech_db: float) -> Clip:
    """Phrases 0.15 s apart, with 0.6 to 1.5 s of room tone on each side. Levels are dBFS RMS.

    tract scales all formants. Speakers here vary more than the training speakers do.
    """
    pitch, tract, parts = rng.uniform(95, 220), rng.uniform(0.86, 1.14), []
    for p in phrases:
        parts += [_vowels(PHRASES[p], pitch, rng, tract), np.zeros(int(0.15 * SR))]
    x = _level(np.concatenate(parts), speech_db)
    a, b = (int(rng.uniform(0.6, 1.5) * SR) for _ in range(2))
    x = np.pad(x, (a, b))
    return Clip(x + _level(_colored(len(x), -0.8, rng), rng.uniform(-55, -35)), kind, " ".join(phrases))


def make_non_speech(per_type: int, seed: int) -> list[Clip]:
    rng = np.random.default_rng(seed)
    return [non_speech(k, rng) for k in NOISE_TYPES for _ in range(per_type)]


def make_speech(per_kind: int, seed: int) -> list[Clip]:
    """Short, repeated and quiet (-30 dBFS) utterances. "thank you" and "bye" are real references here."""
    rng = np.random.default_rng(seed)
    names = [p for p in PHRASES if p != "thanks for watching"]
    pick = lambda: names[rng.integers(len(names))]
    out = [speech([pick()], "short", rng, rng.uniform(-22, -14)) for _ in range(per_kind)]
    out += [speech([pick()] * 3, "repeated", rng, rng.uniform(-22, -14)) for _ in range(per_kind)]
    return out + [speech([pick()], "quiet", rng, -30.0) for _ in range(per_kind)]


def make_long(n: int, seed: int) -> list[Clip]:
    rng = np.random.default_rng(seed)
    names = [p for p in PHRASES if p != "thanks for watching"]
    return [speech([names[i] for i in rng.integers(0, len(names), 10)], "long", rng, -18.0) for _ in range(n)]


@lru_cache(maxsize=1)
def _filters():
    top = 2595 * np.log10(1 + SR / 2 / 700)
    c = 700 * (10 ** (np.linspace(0, top, N_MELS + 2) / 2595) - 1)
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    return np.maximum(0, np.minimum((f - c[:-2, None]) / np.diff(c)[:-1, None], (c[2:, None] - f) / np.diff(c)[1:, None]))


def features(audio):
    """Log-mel with the mean of each frame removed, so that level does not matter."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, N_FFT // 2), N_FFT)[::HOP][: len(audio) // HOP]
    m = np.log10(np.maximum(np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2 @ _filters().T, 1e-9))
    return m - m.mean(1, keepdims=True)


def level_db(audio) -> np.ndarray:
    """RMS level of each 10 ms frame in dBFS."""
    x = audio[: len(audio) // HOP * HOP].reshape(-1, HOP)
    return 10 * np.log10(np.mean(x ** 2, axis=1) + 1e-12)


class Recognizer:
    def __init__(self):
        rng = np.random.default_rng(7)
        X, y = [], []
        for _ in range(150):
            ids = rng.integers(0, len(VOWELS), 6)
            x = _vowels(ids, rng.uniform(95, 220), rng, rng.uniform(0.95, 1.05))
            X.append(features(_level(x, -18) + _level(_colored(len(x), -0.8, rng), rng.uniform(-60, -40))))
            y += [v for v in ids for _ in range(VOWEL // HOP)]
        for _ in range(2):                                  # some, not all, kinds of background
            X.append(features(non_speech("room tone", rng, 0.5).audio))
            y += [len(VOWELS)] * len(X[-1])
        X = np.concatenate(X)
        X = np.c_[X, np.ones(len(X))]
        self.w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ np.eye(len(VOWELS) + 1)[y])

    def __call__(self, audio, null_score: float = NULL) -> list[Emission]:
        s = np.c_[features(audio), np.ones(len(audio) // HOP)] @ self.w
        total, step, found = np.vstack([np.zeros(s.shape[1]), np.cumsum(s, 0)]), VOWEL // HOP, []
        for phrase, ids in PHRASES.items():
            n = len(s) - step * len(ids)
            if n < 0:
                continue
            t = np.arange(n + 1)
            e = sum(total[t + (k + 1) * step, v] - total[t + k * step, v] for k, v in enumerate(ids)) / (step * len(ids))
            e = e + PRIOR.get(phrase, 0.0) - null_score
            for i in np.flatnonzero(e > 0):
                found.append((float(e[i]), int(i), int(i) + step * len(ids), phrase))
        kept = []
        for m, a, b, phrase in sorted(found, reverse=True):   # best first, no overlaps
            if all(b <= x[1] + 3 or a >= x[2] - 3 for x in kept):
                kept.append((m, a, b, phrase))
        return [Emission(p, a * 0.01, b * 0.01, float(1 / (1 + np.exp(-12 * m)))) for m, a, b, p in sorted(kept, key=lambda k: k[1])]


def text_of(emissions) -> str:
    return " ".join(e.text for e in emissions)
