"""Classifier-free guidance arithmetic (reference)."""
from __future__ import annotations

import numpy as np


def guide(eps_uncond, eps_cond, w: float):
    return eps_uncond + w * (eps_cond - eps_uncond)


def to_paper_scale(w: float) -> float:
    return w - 1


def from_paper_scale(w_prime: float) -> float:
    return w_prime + 1


def needs_uncond(w: float) -> bool:
    return w > 1


def calls_per_image(steps: int, w: float) -> int:
    return steps * (2 if needs_uncond(w) else 1)


def rescale(guided, eps_cond, phi: float):
    ratio = eps_cond.std(axis=1, keepdims=True) / guided.std(axis=1, keepdims=True)
    return phi * guided * ratio + (1 - phi) * guided
