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
    raise NotImplementedError("HINT: shift each stream down by its own delay.")


class FrameAssembler:
    """Online inverse of apply_delays: one modeled step in, at most one complete frame out."""

    def __init__(self, delays):
        self.delays, self.steps = list(delays), []

    def step(self, row: np.ndarray) -> np.ndarray | None:
        """Return the newest frame whose tokens are all known, or None during the first max(delays) steps.

        Keep only as many steps as you need.
        """
        raise NotImplementedError("HINT: keep the last max(delays) + 1 steps. In which of them is the token of stream q?")


def theoretical_latency_ms(frame_ms: float, delays) -> float:
    """One frame to hear plus one frame per step of the largest delay (Lesson 13.6)."""
    raise NotImplementedError("HINT: how long until the first frame is complete?")


class RingContext:
    """Attention memory that holds the last `capacity` steps and overwrites the oldest one."""

    def __init__(self, capacity: int, dim: int, sharpness: float = 20.0):
        self.capacity, self.sharpness, self.count = capacity, sharpness, 0
        self.keys, self.values = np.zeros((capacity, dim)), np.zeros((capacity, dim))

    def write(self, key: np.ndarray, value: np.ndarray) -> None:
        raise NotImplementedError("HINT: the slot index wraps around.")

    def read(self, query: np.ndarray) -> np.ndarray:
        """Softmax attention: weights softmax(sharpness * keys @ query) over the steps written so far.

        Slots that were never written take no part. At least one step has been written.
        """
        raise NotImplementedError("HINT: use only the slots that were written. Subtract the largest score before the exponential.")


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
    raise NotImplementedError("HINT: walk through the intervals. Compare three times: the decision, the first sample, and the user's return.")
