"""The reference decoding loop and stability metrics (Lesson 10.3). You write the TODOs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from sampling import Sampler, length_guards, ras_step, window


@dataclass
class Output:
    codes: list[int] = field(default_factory=list)      # without EOS
    fired: list[bool] = field(default_factory=list)     # one entry per sampled code, EOS included
    stop: str = ""                                      # "eos" or "max_len"
    min_len: int = 0
    max_len: int = 0


def generate(session, eos: int, text_tokens: int, s: Sampler, seed: int, prompt_codes=(), prompt_text: int = 0) -> Output:
    """Decode until EOS or max_len codes.

    session       has probs() -> distribution and push(code)
    text_tokens   new text tokens, without the prompt_text tokens of the prompt transcript
    Before min_len codes exist, and if s.mask_eos, EOS has probability 0 and the rest is
    renormalised; do this before any sampling. Draw both uniforms of ras_step at EVERY
    step, as `u_draw, u_escape = rng.random(2)` from default_rng(seed), so that two samplers
    stay aligned under one seed. EOS is not pushed and not stored in codes.
    """
    raise NotImplementedError("HINT: per step, in this order - guard, two uniforms, sample, record, stop or push.")


def excess_ngrams(heard: list[int], text: list[int], n: int = 2) -> int:
    """How many n-gram occurrences in `heard` are repeats that the text does not ask for.

    An n-gram may occur as often as it does in the text. One that is not in the text may
    occur once: it is an error, but not yet a repetition.
    """
    raise NotImplementedError("HINT: count n-grams on both sides, then compare occurrence by occurrence.")


def edit_counts(text: list[int], heard: list[int]) -> tuple[int, int, int]:
    """(substitutions, insertions, deletions) of one minimum-edit alignment, text as reference."""
    raise NotImplementedError("HINT: edit distance, but carry the three counts along the best path.")
