"""Provided. A text-to-image world small enough that the ideal denoiser has a formula.

An "image" is 4 x 4 RGB. A latent has 48 numbers, and decode() maps it to colors with a fixed
gain and a hard clip. There are 12 modes: 4 colors x 3 patterns. A latent is a Gaussian around
one mode, with spread SPREAD. A prompt restricts the modes: "red" allows 3 of them, "red
stripes" allows 1, and an empty prompt allows all 12.

denoise() is the exact noise prediction for the allowed modes. So this world has no model
error: what guidance does here comes from the guidance rule itself.
"""
from __future__ import annotations

import numpy as np

COLORS = {"red": (1.0, -0.6, -0.6), "green": (-0.6, 0.8, -0.6), "blue": (-0.6, -0.4, 1.0), "yellow": (0.8, 0.7, -0.9)}
PATTERNS = ("stripes", "checks", "split")
BOS, EOS, PAD = 0, 1, 2
FILLER = ("a", "photo", "of", "with", "in", "the", "style", "and", "background", "detailed")
VOCAB = {w: i + 3 for i, w in enumerate((*COLORS, *PATTERNS, *FILLER))}
WORD = {i: w for w, i in VOCAB.items()}
SPREAD, GAIN = 0.8, 0.18
DIM = 48


def _means():
    y, x = np.mgrid[0:4, 0:4]
    shapes = {"stripes": np.where(x % 2, 1.0, -1.0), "checks": np.where((x + y) % 2, 1.0, -1.0),
              "split": np.where(y < 2, 1.0, -1.0)}
    out = [np.array(rgb)[None, None, :] + 0.5 * shapes[p][:, :, None] for rgb in COLORS.values() for p in PATTERNS]
    return np.stack(out).reshape(len(out), DIM)


MEANS = _means()                                       # [12, 48]
MODES = [(c, p) for c in COLORS for p in PATTERNS]


def tokenize(text: str) -> list[int]:
    """Content token ids, one per word, without start and end tokens."""
    return [VOCAB[w] for w in text.split()]


def allowed_modes(ids) -> np.ndarray:
    """Boolean [12]: modes that fit every color and pattern word among the ids. [] allows all."""
    words = {WORD[i] for i in ids if i in WORD}
    return np.array([words & set(COLORS) <= {c} and words & set(PATTERNS) <= {p} for c, p in MODES])


def schedule(steps: int) -> np.ndarray:
    """steps + 1 values of alpha-bar from almost pure noise to 1 (clean). Linear betas, 1000 training steps."""
    abar = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
    return np.append(abar[np.linspace(999, 0, steps).round().astype(int)], 1.0)


class World:
    """Counts its work: `batches` calls to denoise() and `rows` evaluated in total."""

    def __init__(self):
        self.batches = self.rows = 0

    def denoise(self, z, abar: float, masks) -> np.ndarray:
        """Exact noise prediction. z is [N, 48]; masks is boolean [N, 12], one condition per row."""
        z, masks = np.asarray(z), np.asarray(masks)
        assert z.shape == (len(masks), DIM) and masks.shape[1] == len(MEANS), "one mask per latent row"
        self.batches += 1
        self.rows += len(z)
        a = np.sqrt(abar)
        var = abar * SPREAD ** 2 + 1 - abar
        logit = -((z[:, None, :] - a * MEANS) ** 2).sum(-1) / (2 * var)
        logit = np.where(masks, logit, -np.inf)
        weight = np.exp(logit - logit.max(1, keepdims=True))
        weight /= weight.sum(1, keepdims=True)
        center = weight @ MEANS
        clean = center + a * SPREAD ** 2 / var * (z - a * center)
        return (z - a * clean) / np.sqrt(1 - abar)


def decode(z) -> np.ndarray:
    """Latents [N, 48] to RGB images [N, 4, 4, 3] in [0, 1]."""
    return np.clip(0.5 + GAIN * np.asarray(z), 0, 1).reshape(-1, 4, 4, 3)


def alignment(rgb, ids) -> np.ndarray:
    """Stand-in for a CLIP score: cosine between each image and the prompt's mean image, both minus grey."""
    want = MEANS[allowed_modes(ids)].mean(0)
    x = rgb.reshape(len(rgb), -1) - 0.5
    return x @ want / (np.linalg.norm(x, axis=1) * np.linalg.norm(want))


def clipped_fraction(z) -> float:
    """Share of latent values that decode() has to clip."""
    return float((np.abs(GAIN * np.asarray(z)) > 0.5).mean())
