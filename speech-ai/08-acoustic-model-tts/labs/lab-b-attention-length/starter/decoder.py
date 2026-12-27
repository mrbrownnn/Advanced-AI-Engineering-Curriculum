"""The attention decoding loop and its two exits (Lesson 8.2). You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from toy import Config, Sentence, dropout, encode, gate_logit, location_score  # noqa: F401


@dataclass(frozen=True)
class Run:
    frames: int                # decoder steps taken; one mel frame per step
    capped: bool               # True when the loop ended without the gate firing
    alignment: np.ndarray      # (frames, L) attention weights, rows sum to 1


def attention_weights(query, memory, location, content_weight: float, location_weight: float) -> np.ndarray:
    """(L,) softmax over encoder positions of
    content_weight * (memory . query) + location_weight * location.
    """
    raise NotImplementedError("HINT: energies can be large. Subtract the maximum before the exponential.")


def gate_fires(logit: float, threshold: float) -> bool:
    """The pinned rule: stop when sigmoid(logit) is strictly above the threshold."""
    raise NotImplementedError("HINT: at threshold 0.5 this is the same as logit > 0.")


def decode(sentence: Sentence, cfg: Config, seed: int = 0) -> Run:
    """Run the loop. Use one generator, np.random.default_rng(seed), for all randomness.

    Before the first step: context = memory[0], cumulative weights = zeros.
    Each step, in this order:
      1. query = dropout(context, cfg.dropout, rng);
      2. location = location_score(cumulative, durations), from PAST weights only;
      3. weights from attention_weights; add them to the cumulative weights;
      4. context = weights . memory, for the next step;
      5. emit the frame, then test gate_logit(cumulative, durations, rng).
    Stop when the gate fires. Otherwise stop when cfg.max_decoder_steps frames exist.
    A gate that fires on the very last allowed frame is a normal stop, not a cap hit.
    """
    raise NotImplementedError("HINT: Lesson 8.2 draws this loop. Record the weights of every step.")
