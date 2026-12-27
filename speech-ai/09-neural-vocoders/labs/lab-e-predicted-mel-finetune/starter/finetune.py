"""Pairing, splitting, scoring and deciding for a predicted-mel fine-tune. You write the TODOs.

Scores are errors in nats: lower is better.
"""
from __future__ import annotations

import numpy as np


def split_clips(clips, validation_speakers, test_speakers, held_texts) -> dict:
    """{"train", "validation", "test"}: lists of clips (objects with .speaker and .text).

    Validation and test clips have an unseen speaker AND an unseen text. Train clips have neither.
    A clip with only one of the two belongs nowhere. Raise ValueError if a speaker is in both sets.
    """
    raise NotImplementedError("HINT: why would a training speaker with a held-out text make the test easier?")


def check_pair(mel_frames: int, samples: int, hop: int) -> None:
    """Raise ValueError unless the mel can belong to this audio frame by frame.

    A correct pair differs by at most ONE hop between mel_frames * hop and samples (padding rules).
    """
    raise NotImplementedError("HINT: a mel from free-running synthesis has its own durations.")


def spectral_error(log_mag, clip) -> float:
    """Mean |predicted - true| log magnitude over all frames and bins of one clip (truth: clip.mag)."""
    raise NotImplementedError("HINT: compare with the recording, never with the input mel.")


def implied_mel(log_mag: np.ndarray, bank: np.ndarray, floor: float) -> np.ndarray:
    """Log-mel [frames, n_mels] of an output given as log magnitude [frames, bins].

    bank is [n_mels, bins]. Assumes a magnitude (power 1) contract.
    """
    raise NotImplementedError("HINT: leave the log domain before you sum bins.")


def choose_steps(predicted_error: dict, truth_error: dict, margin: float) -> int:
    """Pick the fine-tuning length on VALIDATION means. Keys are step counts; 0 is the base model.

    Among lengths whose ground-truth-mel error exceeds the base's by at most `margin`, take the one
    with the lowest predicted-mel error. Ties go to fewer steps.
    """
    raise NotImplementedError("HINT: 0 always qualifies.")


def decide(gain: tuple, regression: tuple, min_gain: float, margin: float) -> str:
    """Release decision from two paired intervals (mean, low, high) on the TEST clips.

    gain        base error minus tuned error on predicted mels (positive = tuned is better)
    regression  tuned error minus base error on ground-truth mels (positive = tuned is worse)
    "ship"          the whole gain interval is >= min_gain and the whole regression interval is <= margin
    "reject"        the whole gain interval is < min_gain, or the whole regression interval is > margin
    "inconclusive"  anything else
    """
    raise NotImplementedError("HINT: compare interval ends, not means.")
