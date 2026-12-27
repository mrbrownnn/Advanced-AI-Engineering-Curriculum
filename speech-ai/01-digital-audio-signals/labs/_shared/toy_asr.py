"""A toy recogniser for the synthetic utterances of signals.py. Provided; not part of any exercise.

It stands in for a pretrained speech recogniser. It is a shared-covariance Gaussian
classifier on log-mel frames with a smoothing and collapse step, fitted in closed form. It knows
7 sound symbols. Its symbol error rate (SER) shows how an input fault moves a fixed model.
It says nothing about the error rate of a real recogniser.

norm="none" feeds absolute log energies, so level matters by construction.
norm="mean" subtracts each clip's mean log energy, so a pure gain cannot matter much.
"""
from __future__ import annotations

import numpy as np

from signals import FRICATIVES, VOWELS, utterance

FS, WIN, HOP, NFFT, MELS = 16000, 400, 160, 512, 24
EVAL_SNR = (3, 20)
CLASSES = ["_", *FRICATIVES, *VOWELS]


def _mel():
    mel = lambda f: 1127 * np.log(1 + np.asarray(f) / 700)
    pts = np.linspace(mel(60), mel(7800), MELS + 2)
    m = mel(np.fft.rfftfreq(NFFT, 1 / FS))
    up = (m - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    down = (pts[2:, None] - m) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


def noisy_clip(rng, snr=(0, 30)):
    """One clip: level -29 to -23 dBFS, white noise `snr` dB below it. Returns (x, labels).

    The recogniser is trained on the default range. Experiments test on EVAL_SNR.
    """
    level = rng.uniform(-29, -23)
    return utterance(rng, FS, level_db=level, noise_db=level - rng.uniform(*snr))


class ToyASR:
    def __init__(self, norm: str = "none", train_clips: int = 150, seed: int = 0):
        """Fit on 16 kHz clips with levels of -29 to -23 dBFS and noise 0 to 30 dB below them."""
        self.norm, self.mel, self.window = norm, _mel(), np.hanning(WIN)
        rng = np.random.default_rng((seed, 77))
        feats, ids = [], []
        for _ in range(train_clips):
            x, labels = noisy_clip(rng)
            f = self.features(x)
            y = np.zeros(len(f), dtype=int)
            centre = (np.arange(len(f)) * HOP + WIN / 2) / FS
            for sym, a, b in labels:
                y[(centre >= a) & (centre < b)] = CLASSES.index(sym)
            feats.append(f)
            ids.append(y)
        feats, ids = np.concatenate(feats), np.concatenate(ids)
        means = np.stack([feats[ids == c].mean(axis=0) for c in range(len(CLASSES))])
        cov = np.cov((feats - means[ids]).T) + 0.05 * np.eye(MELS)
        self.weights = np.linalg.solve(cov, means.T)                    # [MELS, classes]
        self.bias = -0.5 * np.sum(means.T * self.weights, axis=0)

    def features(self, x):
        if len(x) < WIN:
            x = np.pad(x, (0, WIN - len(x)))
        y = np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), WIN)[::HOP] * self.window
        f = np.log(np.abs(np.fft.rfft(y, NFFT)) ** 2 @ self.mel.T + 1e-7)
        return f - f.mean() if self.norm == "mean" else f

    def transcribe(self, x) -> list[str]:
        """Symbols in order. Pauses are removed; runs shorter than 4 frames are ignored.

        Neighbouring equal symbols are merged: the utterances never repeat one."""
        score = self.features(x) @ self.weights + self.bias
        kernel = np.ones(5) / 5
        best = np.stack([np.convolve(c, kernel, mode="same") for c in score.T], axis=1).argmax(axis=1)
        out, start = [], 0
        for i in range(1, len(best) + 1):
            if i == len(best) or best[i] != best[start]:
                if i - start >= 4 and best[start] != 0 and (not out or out[-1] != best[start]):
                    out.append(best[start])
                start = i
        return [CLASSES[c] for c in out]


def edit_distance(ref, hyp) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def errors(model: ToyASR, x, labels) -> tuple[int, int]:
    """(edit errors, reference symbols) for one clip."""
    ref = [s for s, _, _ in labels]
    return edit_distance(ref, model.transcribe(x)), len(ref)


def paired_interval(errors_a, errors_b, ref_lengths, seed: int = 0, draws: int = 1000):
    """SER(b) - SER(a) with a 95% percentile bootstrap over clips: (point, low, high)."""
    d, n = np.subtract(errors_b, errors_a), np.asarray(ref_lengths)
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    boot = d[pick].sum(axis=1) / n[pick].sum(axis=1)
    return float(d.sum() / n.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
