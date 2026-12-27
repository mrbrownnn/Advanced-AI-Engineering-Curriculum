"""Classifier-free guidance arithmetic (Lesson GM3.4). You write this file.

w is the scale in the `diffusers` convention: w = 1 means plain conditional prediction.
Predictions are numpy arrays [N, D], one row per image.
"""
from __future__ import annotations


def guide(eps_uncond, eps_cond, w: float):
    """The guided noise prediction."""
    raise NotImplementedError("HINT: start at the unconditional prediction and move along the difference.")


def to_paper_scale(w: float) -> float:
    """The scale w' that gives the same prediction in the form of Ho and Salimans, Eq. 6."""
    raise NotImplementedError("HINT: what must w' be when there is no guidance?")


def from_paper_scale(w_prime: float) -> float:
    """Inverse of to_paper_scale."""
    raise NotImplementedError("HINT: Lesson GM3.4, step 3.")


def needs_uncond(w: float) -> bool:
    """Whether the pipeline evaluates the unconditional branch. Follow the `diffusers` rule, also below 1."""
    raise NotImplementedError("HINT: Lesson GM3.4, step 4.")


def calls_per_image(steps: int, w: float) -> int:
    """Denoiser evaluations for one image, counting each branch."""
    raise NotImplementedError("HINT: a batch of 2 is two evaluations.")


def rescale(guided, eps_cond, phi: float):
    """Guidance rescale: phi = 0 returns `guided`, phi = 1 gives every image the standard deviation
    of its own conditional prediction, and values between blend the two linearly.
    """
    raise NotImplementedError("HINT: Lesson GM3.4, mitigations. Over which axis is the standard deviation taken?")
