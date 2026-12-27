"""Sequence budget and SpecAugment in frontend units (Lesson 2.7). You write the TODOs.

Hops are in samples. A frame count here follows the Whisper contract: centered framing with
the last frame dropped. Feature matrices are [mel channels, frames].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    """Provided. SpecAugment without time warping, in channels and frames."""
    F: int          # widest frequency mask, channels
    m_F: int        # number of frequency masks
    T: int          # widest time mask, frames
    p: float        # a time mask may cover at most this share of the frames
    m_T: int        # number of time masks


LB = Policy(F=27, m_F=1, T=100, p=1.0, m_T=1)
SM = Policy(F=15, m_F=2, T=70, p=0.2, m_T=2)


def frames(seconds: float, hop: int, sr: int = 16_000) -> int:
    """Feature frames that the encoder receives."""
    raise NotImplementedError("HINT: 30 s at hop 160 gives 3,000, not 3,001.")


def positions(n_frames: int, stride: int) -> int:
    """Encoder positions after a convolution stem of this total stride, padded so that a
    partial last step still gives one position."""
    raise NotImplementedError("HINT: 3 frames at stride 2 give 2 positions.")


def samples_per_position(hop: int, stride: int) -> int:
    """Audio samples that one encoder position stands for."""
    raise NotImplementedError("HINT: two reductions, one after the other.")


def attention_ratio(n_new: int, n_old: int) -> float:
    """Predicted cost of full self-attention at n_new positions relative to n_old."""
    raise NotImplementedError("HINT: every position looks at every position.")


def rederive(policy: Policy, old_hop: int, old_mels: int, new_hop: int, new_mels: int) -> Policy:
    """The policy that keeps the same mask width in seconds and the same share of channels.

    Round F and T to the nearest integer. Keep m_F, m_T and p: decide why p needs no change.
    """
    raise NotImplementedError("HINT: a longer hop needs fewer frames for the same duration.")


def longest_time_mask(policy: Policy, n_frames: int) -> int:
    """Widest time mask, in frames, that this utterance can receive."""
    raise NotImplementedError("HINT: two limits apply. Which one is smaller for a short clip?")


def draw_masks(policy: Policy, n_mels: int, n_frames: int, rng: np.random.Generator) -> list:
    """[(axis, start, width)], axis "mel" or "time": first m_F mel masks, then m_T time masks.

    Widths are uniform on 0..widest INCLUSIVE, starts uniform on [0, size - width). When a
    mask covers everything the start is 0. No mask may run past the end.
    """
    raise NotImplementedError("HINT: does rng.integers include its upper end?")


def apply_masks(feats: np.ndarray, masks: list, fill="mean") -> np.ndarray:
    """A masked copy. fill is "mean" (one number, the mean of feats before masking) or a value."""
    raise NotImplementedError("HINT: compute the mean once, before the first mask.")


def masked_fraction(masks: list, axis: str, size: int) -> float:
    """Share of the axis covered by at least one mask. Overlap counts once."""
    raise NotImplementedError("HINT: mark positions, then count them.")
