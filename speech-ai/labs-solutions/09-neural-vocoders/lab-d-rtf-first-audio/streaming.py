"""Reference: chunked vocoding (Lesson 9.7)."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch


class Step(NamedTuple):
    start: int
    stop: int
    low: int
    high: int


def algorithmic_floor(chunk: int, lookahead: int, hop: int, sample_rate: int) -> float:
    return (chunk + lookahead) * hop / sample_rate


def chunk_plan(frames: int, chunk: int, left: int, lookahead: int) -> list[Step]:
    plan = []
    for start in range(0, frames, chunk):
        stop = min(start + chunk, frames)
        plan.append(Step(start, stop, max(0, start - left), min(frames, stop + lookahead)))
    return plan


def stream(vocoder, mel: torch.Tensor, plan: list[Step], hop: int):
    for s in plan:
        audio = vocoder(mel[:, :, s.low:s.high])
        yield audio[(s.start - s.low) * hop:(s.stop - s.low) * hop]


def edge_error(offline: np.ndarray, streamed: np.ndarray, plan: list[Step], hop: int, width: int = 32) -> dict:
    squared = (np.asarray(streamed, float) - np.asarray(offline, float)) ** 2
    near = np.zeros(len(squared), bool)
    for s in plan[1:]:
        near[max(0, s.start * hop - width):s.start * hop + width] = True
    scale = np.sqrt(np.mean(np.asarray(offline, float) ** 2))
    return {"edge": float(np.sqrt(squared[near].mean()) / scale) if near.any() else 0.0,
            "inside": float(np.sqrt(squared[~near].mean()) / scale)}
