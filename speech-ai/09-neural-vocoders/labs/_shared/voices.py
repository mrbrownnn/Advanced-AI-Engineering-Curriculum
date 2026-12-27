"""Synthetic, seeded speech-like audio for Labs B-E. Not part of any exercise.

An utterance is a string of vowel-like segments, noise bursts and pauses. A "speaker" is a set of
numbers. No recording and no real person's voice is used or imitated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FORMANTS = {                       # centre frequencies in Hz for a formant scale of 1
    "a": (750, 1250, 2600, 3600), "e": (500, 1850, 2550, 3600), "i": (300, 2250, 2950, 3700),
    "o": (480, 880, 2500, 3500), "u": (320, 800, 2300, 3400)}
GAINS, WIDTHS = (1.0, 0.6, 0.3, 0.2), (90, 120, 170, 250)
SOUNDS = (*FORMANTS, "s", "_")     # vowels, a noise burst, a pause
CONTROL = 64                       # samples between control points


@dataclass(frozen=True)
class Speaker:
    name: str
    f0: float          # Hz, middle of the range
    formant_scale: float
    breath: float      # noise level relative to the voice


def speakers(n: int, seed: int = 0) -> list[Speaker]:
    rng = np.random.default_rng((seed, 77))
    return [Speaker(f"spk{i}", float(np.exp(rng.uniform(np.log(95), np.log(230)))),
                    float(rng.uniform(0.9, 1.18)), float(rng.uniform(0.003, 0.02))) for i in range(n)]


def envelope(sound: str, freq: np.ndarray, scale: float) -> np.ndarray:
    """Vocal-tract gain at freq (Hz) with a gentle high-frequency roll-off."""
    total = sum(g / np.sqrt(1 + ((freq - f * scale) / w) ** 2) for f, g, w in zip(FORMANTS[sound], GAINS, WIDTHS))
    return total / (1 + (freq / 3000) ** 2) ** 0.5


def f0_contour(n: int, segment: np.ndarray, spk: Speaker, style: str, sample_rate: int, rng) -> np.ndarray:
    t = np.arange(n) * CONTROL / sample_rate
    if style == "singing":         # held notes with vibrato, higher than speech
        notes = 2 ** (rng.integers(5, 17, segment.max() + 1) / 12)
        return spk.f0 * notes[segment] * 2 ** (0.5 / 12 * np.sin(2 * np.pi * 5.5 * t))
    depth = {"read": 1.5, "expressive": 6.0}[style] / 12          # octaves
    curve = sum(np.sin(2 * np.pi * r * t + rng.uniform(0, 6.28)) for r in (0.45, 1.1)) / 2
    return spk.f0 * 2 ** (depth * curve)


def utterance(spk: Speaker, seed: int, style: str = "read", seconds: float = 2.0, sample_rate: int = 22050,
              text: list[str] | None = None):
    """Return (audio, f0, sound): f0 in Hz per sample (0 = unvoiced); sound = index into SOUNDS per sample.

    `text` fixes the sound sequence; it repeats if it is too short. Audio peaks at 0.5.
    """
    rng = np.random.default_rng((seed, 5))
    n = int(seconds * sample_rate)
    points = n // CONTROL + 2
    sound, segment, i = np.zeros(points, int), np.zeros(points, int), 0
    k = 0
    while i < points:
        pick = text[k % len(text)] if text else SOUNDS[rng.choice(7, p=[.16, .16, .16, .16, .16, .1, .1])]
        length = int(rng.uniform(0.12, 0.26) * sample_rate / CONTROL)
        sound[i:i + length], segment[i:i + length] = SOUNDS.index(pick), k
        i, k = i + length, k + 1
    f0 = f0_contour(points, segment, spk, style, sample_rate, rng)
    soft = np.hanning(9) / np.hanning(9).sum()                    # 9 control points: smooth transitions
    harmonics = np.arange(1, int(sample_rate / 2 / f0.min()) + 1)
    amp = np.zeros((points, len(harmonics)))
    for s, name in enumerate(FORMANTS):
        gate = np.convolve(sound == s, soft, "same")
        on = gate > 0
        freq = f0[on, None] * harmonics
        amp[on] += gate[on, None] * envelope(name, freq, spk.formant_scale) * (freq < sample_rate * 0.49)
    grid = np.arange(points) * CONTROL
    at = np.arange(n)
    f0_full = np.interp(at, grid, f0)
    phase = 2 * np.pi * np.cumsum(f0_full) / sample_rate
    audio = np.zeros(n)
    for h, a in zip(harmonics, amp.T):
        if a.any():
            audio += np.interp(at, grid, a) * np.sin(h * phase + h * h * 0.7)
    noise = rng.standard_normal(n)
    hiss = np.convolve(np.diff(noise, prepend=0.0), [1, -0.6], "same")
    audio += np.interp(at, grid, np.convolve(sound == SOUNDS.index("s"), soft, "same")) * hiss * 0.12
    audio += spk.breath * noise * np.interp(at, grid, np.convolve(sound < 5, soft, "same"))
    labels = sound[np.minimum(at // CONTROL, points - 1)]
    return 0.5 * audio / np.abs(audio).max(), np.where(labels < 5, f0_full, 0.0), labels
