"""Provided. Synthetic voices, two toy TTS systems, a toy vocoder, and two speaker embedders.

A "speaker" is a set of numbers (pitch, resonances, spectral tilt), not a person. Audio is 16 kHz.

    system P    clean output, but the voice drifts 35% of the way to the average voice
    system Q    drifts only 10%, but copies the background noise of the prompt

Both embedders are the same linear discriminant analysis on average spectra. They differ only in
their training data: "clean" saw clean clips, "robust" saw clips with random noise and tilt.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import istft, lfilter, stft

RATE = 16_000
MEAN = np.array([np.log(150), np.log(500), np.log(1500), np.log(2600), 0.5])   # log pitch, 3 log resonances, tilt
SD = np.array([0.25, 0.12, 0.12, 0.08, 0.15])
DRIFT = {"P": 0.35, "Q": 0.10}


def speakers(n: int, seed) -> np.ndarray:
    return MEAN + SD * np.random.default_rng(seed).standard_normal((n, 5))


def speak(voice, noise: float, seed, seconds: float = 0.6) -> np.ndarray:
    """One clip. Content (which vowel) shifts the resonances at random; noise is relative to the speech level."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    f0 = np.exp(voice[0] + 0.04 * rng.standard_normal() + 0.03 * np.sin(np.arange(n) * 2 * np.pi * 4 / RATE))
    x = np.diff(np.floor(np.cumsum(f0) / RATE), prepend=0.0) + 0.01 * rng.standard_normal(n)
    for f in np.exp(voice[1:4] + 0.08 * rng.standard_normal(3)):
        r = np.exp(-np.pi * 100 / RATE)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / RATE), r * r], x)
    x = lfilter([1], [1, -np.clip(voice[4], 0, 0.95)], x)
    return x / x.std() + noise * rng.standard_normal(n)


def synthesize(system: str, voice, prompt_noise: float, seed) -> np.ndarray:
    target = voice + DRIFT[system] * (MEAN - voice)
    return speak(target, prompt_noise if system == "Q" else 0.0, seed)


def resynthesize(x: np.ndarray) -> np.ndarray:
    """A lossy toy vocoder: each frame's spectrum is smoothed over 5 bins and cut above 6 kHz."""
    f, _, z = stft(x, RATE, nperseg=512)
    mag = np.abs(z)
    smooth = np.apply_along_axis(lambda c: np.convolve(c, np.ones(5) / 5, "same"), 0, mag)
    smooth[f > 6000] = 0
    return istft(z / (mag + 1e-9) * smooth, RATE, nperseg=512)[1][: len(x)]


def _spectrum(x: np.ndarray) -> np.ndarray:
    """50 log energies: 30 single bins up to 1.2 kHz, then 20 wide bands. Level removed."""
    win, hop = 400, 200
    idx = np.arange(win) + hop * np.arange((len(x) - win) // hop + 1)[:, None]
    p = (np.abs(np.fft.rfft(x[idx] * np.hanning(win), axis=1)) ** 2).mean(0)
    v = np.log(np.concatenate([p[1:31], [b.mean() for b in np.array_split(p[31:], 20)]]) + 1e-3)
    return v - v.mean()


class Embedder:
    def __init__(self, name: str, seed: int = 0, n_speakers: int = 80, clips: int = 8, dim: int = 8):
        self.name = name
        rng = np.random.default_rng((seed, 1))
        X = []
        for s, voice in enumerate(speakers(n_speakers, (seed, 2))):
            for c in range(clips):
                x = speak(voice, 0.0 if name == "clean" else rng.uniform(0, 0.5), (seed, 3, s, c))
                X.append(_spectrum(x if name == "clean" else lfilter([1], [1, -rng.uniform(-0.3, 0.3)], x)))
        X = np.array(X).reshape(n_speakers, clips, -1)
        self.mean = X.mean((0, 1))
        within = (X - X.mean(1, keepdims=True)).reshape(n_speakers * clips, -1)
        between = X.mean(1) - self.mean
        _, vec = eigh(between.T @ between / n_speakers, within.T @ within / len(within) + 0.05 * np.eye(X.shape[2]))
        self.w = vec[:, -dim:]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Speaker embedding, not normalized to unit length."""
        return (_spectrum(x) - self.mean) @ self.w
