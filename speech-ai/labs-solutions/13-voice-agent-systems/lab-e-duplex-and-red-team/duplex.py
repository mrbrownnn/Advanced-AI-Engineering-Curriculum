"""Frames, delays and memory of a full-duplex model, and one rule for "who speaks when". You write the TODOs.

This is a toy of the mechanism in Lesson 13.6. It is not Moshi and has no weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PAD = -1                             # "no token yet"


def apply_delays(codes: np.ndarray, delays) -> np.ndarray:
    """codes [T, Q] -> modeled steps [T + max(delays), Q].

    Stream q at step s holds the token of frame s - delays[q], and PAD where there is no such frame.
    """
    steps = len(codes) + max(delays)
    out = np.full((steps, codes.shape[1]), PAD, dtype=codes.dtype)
    for q, d in enumerate(delays):
        out[d:d + len(codes), q] = codes[:, q]
    return out


class FrameAssembler:
    """Online inverse of apply_delays: one modeled step in, at most one complete frame out."""

    def __init__(self, delays):
        self.delays, self.steps = list(delays), []

    def step(self, row: np.ndarray) -> np.ndarray | None:
        """Return the newest frame whose tokens are all known, or None during the first max(delays) steps.

        Keep only as many steps as you need.
        """
        depth = max(self.delays)
        self.steps = [*self.steps, np.asarray(row)][-(depth + 1):]
        if len(self.steps) <= depth:
            return None
        return np.array([self.steps[d][q] for q, d in enumerate(self.delays)])


def theoretical_latency_ms(frame_ms: float, delays) -> float:
    """One frame to hear plus one frame per step of the largest delay (Lesson 13.6)."""
    return frame_ms * (1 + max(delays))


class RingContext:
    """Attention memory that holds the last `capacity` steps and overwrites the oldest one."""

    def __init__(self, capacity: int, dim: int, sharpness: float = 20.0):
        self.capacity, self.sharpness, self.count = capacity, sharpness, 0
        self.keys, self.values = np.zeros((capacity, dim)), np.zeros((capacity, dim))

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        self.keys[self.count % self.capacity] = key
        self.values[self.count % self.capacity] = value
        self.count += 1

    def read(self, query: np.ndarray) -> np.ndarray:
        """Softmax attention: weights softmax(sharpness * keys @ query) over the steps written so far.

        Slots that were never written take no part. At least one step has been written.
        """
        n = min(self.count, self.capacity)
        score = self.sharpness * self.keys[:n] @ query
        weight = np.exp(score - score.max())
        return weight @ self.values[:n] / weight.sum()


@dataclass(frozen=True)
class Talker:
    """An agent, reduced to its timing. The same rule describes a cascade and a full-duplex model."""
    wait_ms: float                   # silence before it decides to answer
    after_ms: float                  # from the decision to its first audible sample
    frame_ms: float = 1.0            # it can decide only every frame_ms of silence


@dataclass(frozen=True)
class Answer:
    latency_ms: float                # first sample minus the user's real end; negative = interruption
    value: str                       # the last value the user had said when the agent decided
    withdrawn: int                   # earlier decisions that the returning user stopped in time


def answer(speech, talker: Talker) -> Answer:
    """speech: intervals (start, end, value or None). Return the first answer that becomes audible.

    After each interval the agent decides once the silence reaches wait_ms, rounded UP to whole
    frames. If the user speaks again at or before the decision, there is no decision. If the user speaks
    again after it, but at or before the first audible sample, the decision is withdrawn.
    """
    wait, value, withdrawn = math.ceil(talker.wait_ms / talker.frame_ms) * talker.frame_ms, None, 0
    for i, (_, end, said) in enumerate(speech):
        value = said or value
        back = speech[i + 1][0] if i + 1 < len(speech) else math.inf
        if end + wait >= back:
            continue
        if end + wait + talker.after_ms >= back:
            withdrawn += 1
            continue
        return Answer(end + wait + talker.after_ms - speech[-1][1], value, withdrawn)
    raise AssertionError("the last silence never ends")
