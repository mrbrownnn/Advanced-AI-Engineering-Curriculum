"""Provided. Synthetic vowels with defects, and a TOY quality predictor trained on some of them.

The toy keeps the mechanism of a UTMOS-style strong learner: resample to 16 kHz, one output per
frame, a table of judges of which one fixed row is used, the mean over frames, then 2 * o + 3.
It is a ridge regression on band energies. It is not UTMOS, and its numbers say nothing about it.

Defects have a severity in 0..1, and listeners judge only the severity:
    noise     added white noise               (in the training data)
    dull      treble removed by a filter      (in the training data)
    dropout   short gaps, as a codec makes    (NOT in the training data)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, resample_poly

NATIVE, MODEL_RATE = 24_000, 16_000
JUDGES, JUDGE_ID = 60, 28            # the real Space fixes index 288 of 3000


def quality(severity: float) -> float:
    """Assumed listener opinion on the 1..5 scale: the same for every defect."""
    return 4.5 - 3.0 * severity


def clip(defect: str, severity: float, seed, seconds: float = 0.4) -> np.ndarray:
    """One vowel-like sound at 24 kHz with a random pitch and random resonances."""
    rng = np.random.default_rng(seed)
    n = int(seconds * NATIVE)
    f0 = rng.uniform(90, 240) * (1 + 0.03 * np.sin(2 * np.pi * 4 * np.arange(n) / NATIVE + rng.uniform(0, 6)))
    x = np.diff(np.floor(np.cumsum(f0) / NATIVE), prepend=0.0) + 0.02 * rng.standard_normal(n)
    for f in (rng.uniform(300, 800), rng.uniform(900, 2200), rng.uniform(2400, 3200)):
        r = np.exp(-np.pi * 90 / NATIVE)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / NATIVE), r * r], x)
    x = x / np.sqrt(np.mean(x**2))
    if defect == "noise":
        x = x + 0.01 * 10 ** (1.5 * severity) * rng.standard_normal(n)
    elif defect == "dull":
        x = lfilter([1 - 0.9 * severity], [1, -0.9 * severity], x)
    elif defect == "dropout":
        gap = NATIVE // 50
        for start in rng.choice(n // gap, int(round(0.5 * severity * (n // gap))), replace=False) * gap:
            x[start: start + gap] = 0
    else:
        raise ValueError(defect)
    return x / np.sqrt(np.mean(x**2))


def to_model_rate(x: np.ndarray, method: str = "polyphase") -> np.ndarray:
    """polyphase  24 -> 16 kHz with an anti-aliasing filter (the predictor's own path)
    linear     24 -> 16 kHz by linear interpolation, no filter
    skipped    the 24 kHz samples are passed on as if they were 16 kHz"""
    if method == "polyphase":
        return resample_poly(x, 2, 3)
    if method == "linear":
        return np.interp(np.arange(0, len(x) - 1, NATIVE / MODEL_RATE), np.arange(len(x)), x)
    if method == "skipped":
        return x
    raise ValueError(method)


def frames(x16: np.ndarray) -> np.ndarray:
    """[frames, 25]: 12 log band energies relative to the clip level, their squares, and 1."""
    win, hop = 400, 160
    idx = np.arange(win) + hop * np.arange((len(x16) - win) // hop + 1)[:, None]
    power = np.abs(np.fft.rfft(x16[idx] * np.hanning(win), axis=1)) ** 2
    bands = np.stack([b.mean(1) for b in np.array_split(power[:, 1:], 12, axis=1)], 1)
    z = np.log10(bands + 1e-3) - np.log10(power.mean() + 1e-3)
    return np.concatenate([z, z**2 / 4, np.ones((len(z), 1))], 1)


class ToyPredictor:
    """Trained on `noise` and `dull` clips, each rated by a few of JUDGES simulated judges."""

    def __init__(self, seed: int = 0, clips: int = 400, per_judge: int = 60):
        rng = np.random.default_rng(seed)
        sev = rng.random(clips)
        kind = np.where(rng.random(clips) < 0.5, "noise", "dull")
        X = np.stack([frames(to_model_rate(clip(k, s, (seed, i)))).mean(0) for i, (k, s) in enumerate(zip(kind, sev))])
        y = np.array([quality(s) for s in sev])
        def ridge(A, b, lam):
            return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)
        self.shared = ridge(X, (y - 3) / 2, 1e-1)
        self.table = []                                   # one learned row per judge, added to `shared`
        for _ in range(JUDGES):
            i = rng.choice(clips, per_judge, replace=False)
            strictness = np.where(kind[i] == "noise", rng.normal(0, 0.5), rng.normal(0, 0.5))
            rated = np.clip(np.rint(y[i] + rng.normal(0, 0.45) - strictness * sev[i] + rng.normal(0, 0.6, per_judge)), 1, 5)
            self.table.append(ridge(X[i], (rated - 3) / 2 - X[i] @ self.shared, 3.0))

    def frame_outputs(self, features: np.ndarray, judge_id: int = JUDGE_ID) -> np.ndarray:
        """Outputs o_f in the normalized space, one per frame of frames(to_model_rate(clip)).
        Your affine map turns them into a MOS."""
        return features @ (self.shared + self.table[judge_id])
