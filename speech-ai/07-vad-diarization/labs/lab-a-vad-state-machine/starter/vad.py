"""Frames in, segments out (Lessons 7.1 and 7.2). You write this file.

Positions are in samples. Durations in arguments are in milliseconds. Numpy is allowed.
"""
from __future__ import annotations


def energy_db(x, frame: int, hop: int, eps: float = 1e-10):
    """Log energy per frame in dBFS: 10 log10(mean square + eps).

    x is a 1-D array in full-scale units. Only complete frames count, so the result has
    (len(x) - frame) // hop + 1 values, or none when x is shorter than one frame.
    """
    raise NotImplementedError("HINT: mean of the squares, not square of the mean.")


def energy_scores(energy, quantile: float = 0.1):
    """Energy VAD score: dB above the noise floor. The floor is this quantile of the recording's energies."""
    raise NotImplementedError("HINT: subtract one number per recording.")


def silence_frames(min_silence_ms: float, window: int, sr: int) -> int:
    """N_sil: how many frames below the exit threshold close a segment."""
    raise NotImplementedError("HINT: the rule is silence >= minimum. Count from the first silent frame.")


def speech_frames(min_speech_ms: float, window: int, sr: int) -> int:
    """N_speech: length in frames of the shortest segment that is kept."""
    raise NotImplementedError("HINT: the rule is length > minimum, strictly. Try a minimum that is a whole number of frames.")


def segments(probs, *, threshold=0.5, neg_threshold=None, window=512, sr=16000,
             min_speech_ms=250, min_silence_ms=100, pad_ms=30) -> list[tuple[int, int]]:
    """The state machine of Lesson 7.1. Return [(start, end)] in samples, in time order.

    Frame i starts at sample i * window. The audio is len(probs) * window samples long.
    neg_threshold=None means max(threshold - 0.15, 0.01).
    - Enter speech at p >= threshold.
    - The first p < neg_threshold stores a tentative end at that frame's start.
    - p >= threshold clears the tentative end. Scores between the thresholds do nothing to it.
    - At a frame with p < neg_threshold: close at the tentative end once
      (this frame's start - tentative end) >= minimum silence.
    - Keep a segment only when its length is strictly greater than the minimum speech.
    - A segment still open at the end of the audio ends there, and the same length rule applies.
    - Pad last. Each kept segment grows by pad_ms on both sides, clipped to the audio. When
      the gap between two kept segments is shorter than two pads, each side gets half of it
      (integer division), so segments never overlap.
    """
    raise NotImplementedError("HINT: three pieces of state are enough: in speech?, start, tentative end.")


def make_windows(x, hop: int, mode: str, native: int = 512):
    """Cut audio into the [n, native] windows that the recurrent VAD accepts.

    "native"     hop is ignored: consecutive windows of `native` samples, no overlap
    "padded"     frame i is x[i*hop : (i+1)*hop], followed by zeros up to `native` (hop <= native)
    "rechunked"  window i holds the `native` samples that END where frame i ends, so
                 neighbours overlap. Before the audio starts, use zeros.
    Partial frames at the end are dropped. Raise ValueError for another mode, or for a hop
    above `native` in the last two modes.
    """
    raise NotImplementedError("HINT: for 'rechunked', prepend zeros once, then index.")


def to_frames(probs, window: int, hop: int, n_frames: int):
    """Read scores made on one grid at the frames of another.

    Output frame i covers samples [i*hop, (i+1)*hop) and takes the score of the window that
    contains its centre sample i*hop + hop // 2. Past the last window, repeat the last score.
    """
    raise NotImplementedError("HINT: one integer division gives the window index.")
