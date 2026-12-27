"""Frame-rate arithmetic (Lesson 5.3)."""
from __future__ import annotations

import numpy as np


def frame_seconds(hop: float, subsampling: int) -> float:
    return hop * subsampling


def encoder_frames(n_feature_frames: int, subsampling: int) -> int:
    return -(-n_feature_frames // subsampling)


def frames_needed(tokens) -> int:
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


def is_feasible(n_feature_frames: int, tokens, subsampling: int) -> bool:
    return frames_needed(tokens) <= encoder_frames(n_feature_frames, subsampling)


def perturbed_frames(n_feature_frames: int, speed: float) -> int:
    return int(n_feature_frames / speed)


def attention_score_bytes(batch: int, heads: int, frames: int, bytes_per_value: int = 4) -> int:
    return batch * heads * frames * frames * bytes_per_value


def max_token_rate(hop: float, subsampling: int, repeat_fraction: float = 0.0) -> float:
    return 1 / (frame_seconds(hop, subsampling) * (1 + repeat_fraction))


def conversion_error(frame: int, true_hop: float, assumed_hop: float, subsampling: int) -> float:
    return frame * (frame_seconds(assumed_hop, subsampling) - frame_seconds(true_hop, subsampling))


def paired_wer_difference(errors_a, errors_b, ref_lengths, n_boot: int = 1000, seed: int = 0):
    d = np.asarray(errors_b, dtype=float) - np.asarray(errors_a, dtype=float)
    n = np.asarray(ref_lengths, dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    draws = d[pick].sum(1) / n[pick].sum(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(d.sum() / n.sum()), float(low), float(high)
