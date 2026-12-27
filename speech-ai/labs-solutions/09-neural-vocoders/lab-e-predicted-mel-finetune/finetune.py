"""Reference: pairing, splitting, scoring and deciding for a predicted-mel fine-tune."""
from __future__ import annotations

import numpy as np


def split_clips(clips, validation_speakers, test_speakers, held_texts) -> dict:
    validation_speakers, test_speakers, held_texts = map(set, (validation_speakers, test_speakers, held_texts))
    if validation_speakers & test_speakers:
        raise ValueError("a speaker is in both validation and test")
    held = validation_speakers | test_speakers
    return {"train": [c for c in clips if c.speaker not in held and c.text not in held_texts],
            "validation": [c for c in clips if c.speaker in validation_speakers and c.text in held_texts],
            "test": [c for c in clips if c.speaker in test_speakers and c.text in held_texts]}


def check_pair(mel_frames: int, samples: int, hop: int) -> None:
    if abs(mel_frames * hop - samples) > hop:
        raise ValueError(f"{mel_frames} frames cover {mel_frames * hop} samples, the audio has {samples}")


def spectral_error(log_mag, clip) -> float:
    return float(np.abs(log_mag - clip.mag).mean())


def implied_mel(log_mag: np.ndarray, bank: np.ndarray, floor: float) -> np.ndarray:
    return np.log(np.maximum(np.exp(log_mag) @ bank.T, floor))


def choose_steps(predicted_error: dict, truth_error: dict, margin: float) -> int:
    allowed = [s for s in predicted_error if truth_error[s] - truth_error[0] <= margin]
    return min(allowed, key=lambda s: (predicted_error[s], s))


def decide(gain: tuple, regression: tuple, min_gain: float, margin: float) -> str:
    if gain[1] >= min_gain and regression[2] <= margin:
        return "ship"
    if gain[2] < min_gain or regression[1] > margin:
        return "reject"
    return "inconclusive"
