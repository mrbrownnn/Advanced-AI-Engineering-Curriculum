"""Metrics for a VAD comparison (Lesson 7.2). You write this file.

labels are booleans, True = speech. scores are floats, higher = more speech-like.
"""
from __future__ import annotations


def roc_auc(labels, scores) -> float:
    """Probability that a random speech frame scores above a random non-speech frame.

    A tie counts one half. Raise ValueError when only one class is present.
    """
    raise NotImplementedError("HINT: average ranks (scipy.stats.rankdata) turn the pair count into one sum.")


def f1(labels, decisions) -> float:
    """Frame F1 with speech as the positive class. 0.0 when there is no true positive."""
    raise NotImplementedError("HINT: 2TP / (2TP + FP + FN).")


def all_speech_f1(prior: float) -> float:
    """F1 of the detector that always says speech, when a fraction `prior` of frames is speech."""
    raise NotImplementedError("HINT: recall is 1. What is precision?")


def detection_error_rate(mask, segs) -> float:
    """(false alarm samples + missed samples) / speech samples. No collar.

    mask is a boolean per sample. segs is a list of (start, end) in samples and may run past
    the end of the mask; that part is not scored. Raise ValueError when mask has no speech.
    """
    raise NotImplementedError("HINT: paint the segments onto a mask of the same length.")
