"""Frame-rate arithmetic (Lesson 5.3). You write the TODOs.

A feature frame is one hop (10 ms unless stated). An encoder frame is `subsampling` of them.
Tokens are a list of ids without blanks.
"""
from __future__ import annotations


def frame_seconds(hop: float, subsampling: int) -> float:
    """Duration of one encoder frame in seconds. `hop` is in seconds."""
    raise NotImplementedError("HINT: 10 ms at 4x is 40 ms.")


def encoder_frames(n_feature_frames: int, subsampling: int) -> int:
    """Frames that leave the encoder. Its padded stride-2 convolutions round UP."""
    raise NotImplementedError("HINT: 3000 feature frames at 8x are 375. What are 3001?")


def frames_needed(tokens) -> int:
    """U + r: the smallest number of encoder frames with at least one CTC path."""
    raise NotImplementedError("HINT: Lesson 5.1. Repeats are counted on tokens, not on letters.")


def is_feasible(n_feature_frames: int, tokens, subsampling: int) -> bool:
    """True when at least one CTC path exists for this utterance."""
    raise NotImplementedError("HINT: compare two numbers of ENCODER frames.")


def perturbed_frames(n_feature_frames: int, speed: float) -> int:
    """Feature frames after playing the audio `speed` times faster (rounded down)."""
    raise NotImplementedError("HINT: the text stays the same. The audio gets shorter.")


def attention_score_bytes(batch: int, heads: int, frames: int, bytes_per_value: int = 4) -> int:
    """Bytes of one layer's (batch, heads, T, T) score tensor. `frames` counts encoder frames."""
    raise NotImplementedError("HINT: every frame scores every frame, in every head.")


def max_token_rate(hop: float, subsampling: int, repeat_fraction: float = 0.0) -> float:
    """Highest tokens per second that stays feasible when r = repeat_fraction * U."""
    raise NotImplementedError("HINT: solve U + r = T for U / duration.")


def conversion_error(frame: int, true_hop: float, assumed_hop: float, subsampling: int) -> float:
    """Reported time minus true time (s) of an encoder frame's start, when code assumes the wrong hop."""
    raise NotImplementedError("HINT: does the error stay constant through the file?")


def paired_wer_difference(errors_a, errors_b, ref_lengths, n_boot: int = 1000, seed: int = 0):
    """(point, low, high) of pooled WER(b) - WER(a) on the SAME utterances.

    errors_*: edit errors per utterance. ref_lengths: reference words per utterance.
    95% percentile bootstrap over utterances. Each draw takes both systems' errors together.
    """
    raise NotImplementedError("HINT: resample utterances, not words. One draw picks one set for both systems.")
