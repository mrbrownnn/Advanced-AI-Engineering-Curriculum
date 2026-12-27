"""Provided for LAB A. Synthetic "speech", noise, and a toy recurrent VAD.

All audio is generated from seeded code. A "speaker" is a pitch and three formant
frequencies, nothing more. The toy VAD is a small GRU over 24 log band energies. Like
Silero it was built for windows of 512 samples at 16 kHz and keeps a state between
windows. It is not Silero, and its scores say nothing about Silero.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from scipy.signal import lfilter

torch.set_num_threads(1)
SR, NATIVE, BANDS, HIDDEN = 16000, 512, 24, 24
NOISES = ("white", "babble", "music")
WEIGHTS = pathlib.Path(__file__).resolve().parents[1] / "lab-a-vad-state-machine" / "fixtures" / "toy_vad.npz"
VOWELS = np.array([[730, 1090, 2440], [270, 2290, 3010], [300, 870, 2240], [530, 1840, 2480], [570, 840, 2410]])


def _syllable(rng, n, f0, scale):
    """A pitch pulse train (or noise, for one syllable in five) through three resonators."""
    if rng.random() < 0.2:
        return 0.3 * np.diff(rng.standard_normal(n + 1)) * np.hanning(n)
    phase = np.cumsum(f0 * (1 + 0.1 * np.sin(np.linspace(0, np.pi, n))) / SR)
    x = np.diff(np.floor(phase), prepend=0.0) + 0.02 * rng.standard_normal(n)
    for f in VOWELS[rng.integers(len(VOWELS))] * scale:
        r = np.exp(-np.pi * 90 / SR)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
    return x / (np.sqrt(np.mean(x**2)) + 1e-9) * np.hanning(n) ** 0.5


def talk(rng, seconds: float, speech_share: float):
    """(audio, mask). mask[n] is True inside a talk burst, dips between syllables included."""
    n = int(seconds * SR)
    x, mask = np.zeros(n), np.zeros(n, bool)
    f0, scale = rng.uniform(90, 240), rng.uniform(0.9, 1.15)
    burst = 1.4
    at = int(rng.uniform(0, 0.5) * SR)
    while at < n:
        length = int(rng.uniform(0.3, 2 * burst - 0.3) * SR)
        end, start = min(n, at + length), at
        while at < end:
            m = min(int(rng.uniform(0.1, 0.25) * SR), end - at)
            if m < 200:
                break
            x[at:at + m] = _syllable(rng, m, f0, scale) * rng.uniform(0.4, 1.0)
            at += m
        mask[start:end] = True
        gap = burst * (1 - speech_share) / speech_share
        at = end + int(rng.uniform(0.4, 1.6) * gap * SR)
    return x, mask


def noise(rng, kind: str, n: int):
    if kind == "white":
        x = rng.standard_normal(n)
    elif kind == "babble":
        x = sum(talk(rng, n / SR, 0.8)[0] for _ in range(5))
    elif kind == "music":
        t, x = np.arange(n) / SR, np.zeros(n)
        for start in range(0, n, SR // 2):
            root = 110 * 2 ** (rng.integers(0, 24) / 12)
            seg = t[start:start + SR // 2]
            for ratio in (1, 1.26, 1.5, 2, 3):
                x[start:start + SR // 2] += np.sin(2 * np.pi * root * ratio * seg + rng.uniform(0, 6)) / ratio
    else:
        raise ValueError(kind)
    return x / np.sqrt(np.mean(x**2))


def recording(seed, kind: str = "white", snr_db: float = 10.0, seconds: float = 8.0, speech_share: float = 0.5):
    """One noisy recording: (audio, speech mask). SNR uses speech power inside bursts only."""
    rng = np.random.default_rng(seed)
    x, mask = talk(rng, seconds, speech_share)
    if mask.any():
        x = x / np.sqrt(np.mean(x[mask] ** 2))
    y = x + noise(rng, kind, len(x)) * 10 ** (-snr_db / 20)
    return 0.05 * y, mask


def frame_labels(mask, hop: int):
    """True where at least half of the frame's samples are speech. The last partial frame is dropped."""
    n = len(mask) // hop
    return mask[: n * hop].reshape(n, hop).mean(axis=1) >= 0.5


_edges = np.geomspace(100, 7800, BANDS + 1) / (SR / NATIVE)
_BANK = np.array([[lo <= k < max(hi, lo + 1) for k in range(NATIVE // 2 + 1)]
                  for lo, hi in zip(_edges, _edges[1:])], float)


def features(windows):
    windows = np.asarray(windows, float)
    if windows.ndim != 2 or windows.shape[1] != NATIVE:
        raise ValueError(f"the toy VAD takes [n, {NATIVE}] windows, got {windows.shape}")
    power = np.abs(np.fft.rfft(windows * np.hanning(NATIVE), axis=1)) ** 2
    return torch.tensor((np.log(power @ _BANK.T + 1e-5) + 2) / 4, dtype=torch.float32)


class ToyVAD(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(BANDS, HIDDEN, batch_first=True)
        self.out = torch.nn.Linear(HIDDEN, 1)

    def forward(self, feats):
        return self.out(self.gru(feats)[0])[..., 0]

    @torch.no_grad()
    def probs(self, windows, reset: str = "recording"):
        """Speech probability per window. reset="recording" keeps the state across the
        windows of this call; reset="window" starts every window from a zero state."""
        f = features(windows)
        f = {"recording": f[None], "window": f[:, None]}[reset]
        return torch.sigmoid(self(f)).reshape(-1).numpy().astype(float)


def load(path=WEIGHTS) -> ToyVAD:
    model = ToyVAD()
    with np.load(path) as z:
        model.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
    return model.eval()
