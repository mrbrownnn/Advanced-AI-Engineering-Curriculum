"""The HiFi-GAN objective in NumPy (Lesson 9.4). You write the TODOs.

`real` and `fake` are lists with one array of scores per sub-discriminator. Feature lists have one
more level: features[k][i] is layer i of sub-discriminator k.
"""
from __future__ import annotations

import numpy as np


def discriminator_loss(real, fake) -> float:
    """Least-squares GAN loss, summed over sub-discriminators."""
    raise NotImplementedError("HINT: real is pushed to 1 and generated to 0; average inside each score map.")


def generator_loss(fake) -> float:
    """Adversarial part of the generator loss, summed over sub-discriminators."""
    raise NotImplementedError("HINT: the generator wants its output scored as real.")


def feature_loss(real_features, fake_features) -> float:
    """Feature matching AS THE PINNED CODE RETURNS IT, including any constant applied inside."""
    raise NotImplementedError("HINT: L1 mean per layer, then a sum. Lesson 9.4 says where the weight 2 lives.")


def budget(adversarial: float, feature_returned: float, mel_l1: float, mel_weight: float) -> dict:
    """{"total", "mel_share"}. feature_returned is the return value of feature_loss."""
    raise NotImplementedError("HINT: is there any weight left to apply to feature_returned?")


def period_grid(x: np.ndarray, period: int) -> np.ndarray:
    """[ceil(T / period), period]: the multi-period discriminator's view. Reflect-pad the end if needed."""
    raise NotImplementedError("HINT: one row holds `period` neighbouring samples; a column holds samples `period` apart.")
