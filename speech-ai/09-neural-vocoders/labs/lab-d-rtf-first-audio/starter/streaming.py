"""Chunked vocoding: which frames go in, which samples come out (Lesson 9.7). You write the TODOs."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch


class Step(NamedTuple):
    start: int     # first frame whose samples this step emits
    stop: int      # one past the last frame it emits
    low: int       # first frame fed to the network (left context included)
    high: int      # one past the last frame fed (lookahead included)


def algorithmic_floor(chunk: int, lookahead: int, hop: int, sample_rate: int) -> float:
    """Seconds of audio that must exist before the first sample can be computed."""
    raise NotImplementedError("HINT: (C + L) frames. Does left context belong in it?")


def chunk_plan(frames: int, chunk: int, left: int, lookahead: int) -> list[Step]:
    """Steps that emit every frame exactly once, in order. Context is cut at the ends of the utterance."""
    raise NotImplementedError("HINT: the last chunk may be short, and no context exists before frame 0.")


def stream(vocoder, mel: torch.Tensor, plan: list[Step], hop: int):
    """Yield one 1-D tensor per step: exactly hop * (stop - start) samples.

    vocoder(mel[:, :, low:high]) returns hop * (high - low) samples.
    """
    raise NotImplementedError("HINT: samples made from context frames were or will be emitted by another step.")


def edge_error(offline: np.ndarray, streamed: np.ndarray, plan: list[Step], hop: int, width: int = 32) -> dict:
    """How much chunking changed the signal, relative to the RMS of `offline`.

    {"edge": RMS error within `width` samples on each side of every INNER chunk boundary,
     "inside": RMS error everywhere else}, both divided by the RMS of offline. "edge" is 0 with one chunk.
    """
    raise NotImplementedError("HINT: compare with the unchunked output. A click is an error that sits at the edges.")
