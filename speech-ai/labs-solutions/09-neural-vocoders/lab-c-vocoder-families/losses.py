"""Reference: the HiFi-GAN objective in NumPy (Lesson 9.4)."""
from __future__ import annotations

import numpy as np


def discriminator_loss(real, fake) -> float:
    return float(sum(np.mean((np.asarray(r) - 1) ** 2) + np.mean(np.asarray(f) ** 2) for r, f in zip(real, fake)))


def generator_loss(fake) -> float:
    return float(sum(np.mean((np.asarray(f) - 1) ** 2) for f in fake))


def feature_loss(real_features, fake_features) -> float:
    total = sum(np.mean(np.abs(np.asarray(r) - np.asarray(f)))
                for rs, fs in zip(real_features, fake_features) for r, f in zip(rs, fs))
    return float(2 * total)


def budget(adversarial: float, feature_returned: float, mel_l1: float, mel_weight: float) -> dict:
    total = adversarial + feature_returned + mel_weight * mel_l1
    return {"total": total, "mel_share": mel_weight * mel_l1 / total}


def period_grid(x: np.ndarray, period: int) -> np.ndarray:
    short = -len(x) % period
    return np.pad(x, (0, short), mode="reflect").reshape(-1, period)
