"""Provided. Synthetic vowel audio, a log-mel front end, and a tiny trained recognizer.

This is NOT Whisper. It keeps three parts of the mechanism: a fixed 30 s window, a first
decoder step that scores languages, and a language token that changes what is decoded.

Languages are parameter sets. Each trained language has five vowels (formant triples). A
word is two vowels of 0.25 s, so every word lasts 0.5 s and has a name such as `x01:13`.
The codes other than `en` are invented, and `en` is not English speech either: it only
keeps its place as the first language token. The lexicons do not overlap, so a word
decoded under the wrong language is always wrong. That is an assumption of this toy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SR, HOP, N_FFT, VOWEL, WORD = 16_000, 160, 400, 4_000, 8_000
WINDOW = 30 * SR
# Formant frequencies in Hz: invented values, not measurements of any language.
VOWELS = {
    "en": [(300, 2300, 3000), (450, 1900, 2600), (700, 1200, 2500), (500, 900, 2400), (320, 800, 2300)],
    "x01": [(360, 2050, 2800), (560, 1650, 2450), (780, 1450, 2750), (600, 1050, 2900), (400, 1100, 2200)],
    "x02": [(390, 2150, 2900), (590, 1750, 2550), (740, 1350, 2650), (570, 1000, 2800), (430, 1000, 2100)],
}
TRAINED = tuple(VOWELS)
# Assumed bias of the first step: the most frequent training language gets more, unseen ones almost none.
PRIOR = {"en": 1.0, "x01": 0.0, "x02": 0.0}
UNSEEN, TEXT_TOKEN, EVIDENCE = -6.0, -12.0, 10.0


def language_codes(n: int) -> list[str]:
    return ["en"] + [f"x{i:02d}" for i in range(1, n)]


def say(language: str, words: list[int], pitch: float, rng: np.random.Generator) -> np.ndarray:
    """Harmonics of `pitch` Hz shaped by three formants. words are numbers 0..24."""
    t = np.arange(VOWEL) / SR
    out = []
    for v in (v for w in words for v in divmod(w, 5)):
        f0 = pitch * rng.uniform(0.95, 1.05)
        f = f0 * np.arange(1, int(4000 / f0) + 1)
        amp = sum(a * np.exp(-0.5 * ((f - c * rng.uniform(0.97, 1.03)) / 130) ** 2)
                  for a, c in zip((1.0, 0.7, 0.4), VOWELS[language][v])) + 0.01
        out.append((amp[:, None] * np.sin(2 * np.pi * f[:, None] * t)).sum(0) * 0.1)
    return np.concatenate(out) if out else np.zeros(0)


def make_file(parts: list[tuple[str, float]], seed: int, pitch: float = 140.0, noise: float = 0.01):
    """parts is [(language or "silence", seconds)]. Returns (samples, [(start sample, word)])."""
    rng = np.random.default_rng(seed)
    audio, words, at = [], [], 0
    for name, seconds in parts:
        n = round(seconds * SR)
        if name == "silence":
            audio.append(np.zeros(n))
        else:
            ids = [int(w) for w in rng.integers(0, 25, n // WORD)]
            words += [(at + i * WORD, f"{name}:{w}") for i, w in enumerate(ids)]
            clip = say(name, ids, pitch, rng)
            audio.append(np.pad(clip, (0, n - len(clip))))
        at += n
    x = np.concatenate(audio)
    return x + noise * rng.standard_normal(len(x)), words


@lru_cache(maxsize=None)
def mel_filters(n_mels: int) -> np.ndarray:
    top = 2595 * np.log10(1 + SR / 2 / 700)
    centers = 700 * (10 ** (np.linspace(0, top, n_mels + 2) / 2595) - 1)
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    lo, mid, hi = centers[:-2, None], centers[1:-1, None], centers[2:, None]
    w = np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
    empty = w.sum(1) == 0                     # narrow low filters can miss every FFT bin
    w[empty, np.abs(f - mid[empty]).argmin(1)] = 1
    return w


def log_mel(samples: np.ndarray, n_mels: int) -> np.ndarray:
    """(n_mels, len(samples) // HOP) log10 mel energies: 25 ms windows, 10 ms stride."""
    x = np.pad(samples, N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][: len(samples) // HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    return np.log10(np.maximum(mel_filters(n_mels) @ power.T, 1e-6))


class ToyCheckpoint:
    """A linear frame classifier (ridge regression) with an AED-like interface."""

    def __init__(self, n_mels: int, n_languages: int):
        self.n_mels, self.languages = n_mels, language_codes(n_languages)
        rng = np.random.default_rng(5)
        feats, labels = [], []
        for li, lang in enumerate(TRAINED):
            for pitch in (100, 130, 165, 210):
                ids = [int(w) for w in rng.integers(0, 25, 30)]
                x = say(lang, ids, pitch, rng)
                feats.append(log_mel(x + 0.01 * rng.standard_normal(len(x)), n_mels))
                labels += [5 * li + v for w in ids for v in divmod(w, 5) for _ in range(VOWEL // HOP)]
        quiet = np.concatenate([np.zeros(4 * SR), 0.01 * rng.standard_normal(4 * SR)])
        feats.append(log_mel(quiet, n_mels))
        labels += [15] * feats[-1].shape[1]
        X = np.concatenate(feats, axis=1).T
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        X = np.c_[(X - self.mean) / self.std, np.ones(len(X))]
        self.w = np.linalg.solve(X.T @ X + 10 * np.eye(X.shape[1]), X.T @ np.eye(16)[labels])

    def _scores(self, mel: np.ndarray) -> np.ndarray:
        if mel.shape[0] != self.n_mels:
            raise ValueError(f"mel has {mel.shape[0]} bins, checkpoint expects {self.n_mels}")
        return np.c_[(mel.T - self.mean) / self.std, np.ones(mel.shape[1])] @ self.w

    def first_step(self, mel: np.ndarray, table) -> np.ndarray:
        """Logits over the whole vocabulary at the position after sot."""
        best = self._scores(mel).argmax(1)
        z = np.full(table.vocab, TEXT_TOKEN)
        for code, i in table.languages.items():
            z[i] = UNSEEN
        for li, lang in enumerate(TRAINED):
            z[table.languages[lang]] = PRIOR[lang] + EVIDENCE * np.mean(best // 5 == li)
        z[table.nospeech] = EVIDENCE * np.mean(best == 15)
        return z

    def transcribe(self, mel: np.ndarray, language: str) -> list[str]:
        """Words of one window. Only the vowels of `language` compete, as if set by its token."""
        s = self._scores(mel)
        li, step, words = TRAINED.index(language), VOWEL // HOP, []
        for a in range(0, s.shape[0] - 2 * step + 1, 2 * step):
            pair = [s[a + k * step + 3: a + (k + 1) * step - 3].mean(0) for k in (0, 1)]
            if all(p.argmax() == 15 for p in pair):
                continue
            v = [int(p[5 * li: 5 * li + 5].argmax()) for p in pair]
            words.append(f"{language}:{5 * v[0] + v[1]}")
        return words
