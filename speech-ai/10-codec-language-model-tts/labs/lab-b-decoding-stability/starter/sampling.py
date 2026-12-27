"""Repetition-aware sampling and length guards (Lesson 10.3). You write the TODOs.

A distribution p is a 1-D NumPy array that sums to 1; the index is the code. `history` is a
list of codes, oldest first. Which codes belong in it depends on the rule, see `window`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sampler:
    rule: str = "code"        # "paper" (VALL-E 2 Algorithm 1), "code" (CosyVoice port) or "none"
    top_p: float = 0.8
    top_k: int = 25
    win: int = 10
    tau: float = 0.1
    mask_eos: bool = True     # forbid EOS before the minimum length


def pick(p, u: float) -> int:
    """Provided. Code whose slice of [0, 1) holds u; never a zero-probability code."""
    cum = np.cumsum(p)
    return int(np.searchsorted(cum, u * cum[-1], side="right"))


def nucleus(p, top_p: float, top_k: int) -> np.ndarray:
    """Truncated and renormalised copy of p.

    Walk the codes from most to least likely (ties: lower index first). Keep a code while
    the mass kept BEFORE it is below top_p and fewer than top_k codes are kept.
    """
    raise NotImplementedError("HINT: sort first. Is the code that crosses top_p kept or dropped?")


def window(prompt: list[int], generated: list[int], rule: str) -> list[int]:
    """The code sequence that the rule looks back on: the paper and the port differ here."""
    raise NotImplementedError("HINT: which codes does the paper call the preceding sequence, and which list does the port pass?")


def fires(draw: int, history: list[int], win: int, tau: float, rule: str) -> bool:
    """Does the rule reject this draw? Early in a generation history is shorter than win.

    The two rules use different counts and different inequalities. "none" never fires.
    """
    raise NotImplementedError("HINT: write out m first, then each rule's inequality in terms of m.")


def escape(p, draw: int, rule: str) -> np.ndarray:
    """Distribution of the replacement after the rule fired on `draw`.

    p is the full distribution, not the nucleus. Do not modify it. If the port would leave
    no mass at all, return p.
    """
    raise NotImplementedError("HINT: one rule rolls again, the other forbids the old answer.")


def emitted_distribution(p, history: list[int], s: Sampler) -> np.ndarray:
    """Exact distribution of the emitted code: every possible nucleus draw, kept or replaced."""
    raise NotImplementedError("HINT: split each possible draw into kept and replaced, then add.")


def ras_step(p, history: list[int], s: Sampler, u_draw: float, u_escape: float) -> tuple[int, bool]:
    """One sampled step: (code, fired). Use pick with u_draw, and with u_escape if the rule fires."""
    raise NotImplementedError("HINT: which distribution does the first draw use, and which does the second use?")


def length_guards(text_len: int, prompt_text_len: int, low: float = 2, high: float = 20) -> tuple[int, int]:
    """(min_len, max_len) in speech tokens. text_len includes the prompt text."""
    raise NotImplementedError("HINT: the prompt transcript has already been spoken.")
