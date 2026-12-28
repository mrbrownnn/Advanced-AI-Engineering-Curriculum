"""Reference implementation of LAB D."""
from __future__ import annotations

import math

import numpy as np
import torch


def alpha_bars():
    betas = 1 / (1 + np.exp(-np.linspace(-6, 6, 1000))) * (0.5e-2 - 1e-5) + 1e-5
    return np.cumprod(1 - betas)


def diffuse(images, step: int, seed: int):
    abar = alpha_bars()[step]
    eps = np.random.default_rng(seed).normal(size=images.shape)
    return (math.sqrt(abar) * images + math.sqrt(1 - abar) * eps).astype(np.float32)


def plausible(logits, beta: float):
    if beta == 0:
        return torch.ones_like(logits, dtype=torch.bool)
    return logits >= math.log(beta) + logits.max(-1, keepdim=True).values


def constrain(logits, beta: float):
    return logits.masked_fill(~plausible(logits, beta), -math.inf)


def contrast(clean, noisy, alpha: float, beta: float):
    return ((1 + alpha) * clean - alpha * noisy).masked_fill(~plausible(clean, beta), -math.inf)


def push_yes(logits, yes: int, no: int, mass: float = 0.2, gap: float = 0.5):
    p = logits.softmax(-1)
    hit = (p[:, yes] + p[:, no] > mass) & ((p[:, yes] - p[:, no]).abs() < gap)
    out = logits.clone()
    out[hit] = -math.inf
    out[hit, yes] = 0.0
    return out


def match_bias(margins, target_yes: float) -> float:
    m = np.sort(np.asarray(margins, float))[::-1]
    k = round(target_yes * len(m))
    if k == 0:
        return float(-m[0] - 1)
    if k == len(m):
        return float(-m[-1] + 1)
    return float(-(m[k - 1] + m[k]) / 2)


def flips(before, after, labels) -> dict[str, int]:
    up = [y for b, a, y in zip(before, after, labels, strict=True) if (b, a) == ("no", "yes")]
    down = [y for b, a, y in zip(before, after, labels, strict=True) if (b, a) == ("yes", "no")]
    return {"no_to_yes": len(up), "no_to_yes_right": up.count("yes"), "yes_to_no": len(down), "yes_to_no_right": down.count("no")}


def flip_share(d_acc: float, d_yes: float) -> float | None:
    return None if d_yes == 0 else (1 + d_acc / d_yes) / 2
