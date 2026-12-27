"""Seeded synthetic audio: formant vowels, noisy vowels, and chords. No recordings.

A "speaker" is a set of parameters (pitch, formant scale, spectral tilt), not a person.
"""
from dataclasses import dataclass

import numpy as np

FS = 16_000          # samples per second
HOP = 160            # 10 ms: one mel frame
N_FFT = 512
N_MELS = 40
# Rough first three formants in Hz for eight vowel-like sounds.
PHONES = np.array([[300, 2300, 3000], [400, 2000, 2600], [550, 1800, 2500], [700, 1700, 2450],
                   [750, 1150, 2500], [580, 900, 2450], [450, 1050, 2300], [320, 850, 2250]], float)


@dataclass(frozen=True)
class Speaker:
    f0: float       # mean pitch in Hz
    scale: float    # multiplies every formant
    tilt: float     # source slope in dB per octave (negative)


@dataclass
class Utterance:
    wave: np.ndarray      # [samples], peak near 0.5
    mel: np.ndarray       # [frames, N_MELS], in dB
    phones: np.ndarray    # [frames], index into PHONES (-1 for music)
    speaker: int          # -1 for music
    uid: int


def speakers(n, seed=0):
    rng = np.random.default_rng(seed)
    return [Speaker(rng.uniform(90, 230), rng.uniform(0.88, 1.16), rng.uniform(-9, -4)) for _ in range(n)]


def _mel_bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(60), mel(7600), N_MELS + 2) / 2595) - 1)
    f = np.fft.rfftfreq(N_FFT, 1 / FS)
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


_BANK = _mel_bank()


def log_mel(wave):
    """[samples] -> [samples // HOP, N_MELS] in dB, floored at -50 dB. Centred 25 ms windows."""
    n = len(wave) // HOP
    x = np.pad(wave, N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:n]
    window = np.zeros(N_FFT)
    window[56:456] = np.hanning(400)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 / 400
    return 10 * np.log10(power @ _BANK.T + 1e-5)


def _harmonics(f0, amplitude):
    """Sum of harmonics. f0: [T] Hz per sample. amplitude(k, frequency) -> [T]."""
    phase = 2 * np.pi * np.cumsum(f0) / FS
    out = np.zeros(len(f0))
    for k in range(1, int(7000 / f0.min()) + 1):
        out += amplitude(k, k * f0) * np.sin(k * phase)
    return out


def speech(speaker, seconds, rng):
    """Returns (wave, phone per mel frame). Phones last 60-180 ms with short transitions."""
    n_frames = int(round(seconds * FS / HOP))
    phones, last = [], -1
    while len(phones) < n_frames:
        p = int(rng.choice([i for i in range(len(PHONES)) if i != last]))
        phones += [p] * int(rng.integers(6, 19))
        last = p
    phones = np.array(phones[:n_frames])
    kernel = np.ones(5) / 5
    track = np.stack([np.convolve(np.pad(PHONES[phones, i], 2, mode="edge"), kernel, "valid") for i in range(3)])
    t = np.arange(n_frames * HOP)
    grid = np.arange(n_frames) * HOP + HOP / 2
    formants = [np.interp(t, grid, row) * speaker.scale for row in track]
    f0 = speaker.f0 * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t / FS + rng.uniform(0, 6)))

    def amplitude(k, f):
        envelope = sum(g / (1 + ((f - c) / bw) ** 2) for c, bw, g in zip(formants, (70, 110, 160), (1.0, 0.6, 0.35)))
        return (envelope + 0.003) * k ** (speaker.tilt / 6.02)

    wave = _harmonics(f0, amplitude)
    return 0.5 * wave / np.abs(wave).max(), phones


def music(seconds, rng):
    """Chords of three decaying notes with bright partials."""
    wave = np.zeros(int(round(seconds * FS)))
    start = 0
    while start < len(wave):
        n = min(int(rng.uniform(0.25, 0.6) * FS), len(wave) - start)
        t = np.arange(n) / FS
        for note in rng.choice(np.arange(-24, 25), 3, replace=False):
            f = np.full(n, 330 * 2 ** (note / 12))
            decay, slope = rng.uniform(1, 6), rng.uniform(0.6, 1.4)
            wave[start:start + n] += _harmonics(f, lambda k, _: k ** -slope * np.exp(-decay * np.sqrt(k) * t))
        start += n
    return 0.5 * wave / np.abs(wave).max()


def corpus(kind, n, seconds=2.0, seed=0, voices=None, snr_db=8.0):
    """n utterances of kind "clean", "noisy" (white noise at snr_db) or "music"."""
    rng = np.random.default_rng([seed, {"clean": 0, "noisy": 1, "music": 2}[kind]])
    voices = voices or speakers(6)
    out = []
    for uid in range(n):
        if kind == "music":
            wave, who = music(seconds, rng), -1
            phones = np.full(len(wave) // HOP, -1)
        else:
            who = uid % len(voices)
            wave, phones = speech(voices[who], seconds, rng)
            if kind == "noisy":
                wave = wave + rng.normal(size=len(wave)) * wave.std() * 10 ** (-snr_db / 20)
        out.append(Utterance(wave, log_mel(wave), phones, who, uid))
    return out
