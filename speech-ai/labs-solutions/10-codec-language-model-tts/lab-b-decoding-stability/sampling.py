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
    order = np.argsort(-p, kind="stable")
    before = np.cumsum(p[order]) - p[order]
    keep = order[(before < top_p) & (np.arange(len(p)) < top_k)]
    out = np.zeros_like(p, dtype=float)
    out[keep] = p[keep]
    return out / out.sum()


def window(prompt: list[int], generated: list[int], rule: str) -> list[int]:
    """The code sequence that the rule looks back on: the paper and the port differ here."""
    return prompt + generated if rule == "paper" else generated


def fires(draw: int, history: list[int], win: int, tau: float, rule: str) -> bool:
    """Does the rule reject this draw? Early in a generation history is shorter than win.

    The two rules use different counts and different inequalities. "none" never fires.
    """
    m = history[-win:].count(draw)
    if rule == "paper":
        return (1 + m) / win > tau + 1e-12
    return rule == "code" and m >= win * tau


def escape(p, draw: int, rule: str) -> np.ndarray:
    """Distribution of the replacement after the rule fired on `draw`.

    p is the full distribution, not the nucleus. Do not modify it. If the port would leave
    no mass at all, return p.
    """
    if rule == "paper":
        return p
    out = np.array(p, dtype=float)
    out[draw] = 0
    return out / out.sum() if out.sum() > 0 else p


def emitted_distribution(p, history: list[int], s: Sampler) -> np.ndarray:
    """Exact distribution of the emitted code: every possible nucleus draw, kept or replaced."""
    q = nucleus(p, s.top_p, s.top_k)
    out = np.zeros_like(q)
    for c in np.flatnonzero(q):
        if fires(int(c), history, s.win, s.tau, s.rule):
            out += q[c] * escape(p, int(c), s.rule)
        else:
            out[c] += q[c]
    return out


def ras_step(p, history: list[int], s: Sampler, u_draw: float, u_escape: float) -> tuple[int, bool]:
    """One sampled step: (code, fired). Use pick with u_draw, and with u_escape if the rule fires."""
    draw = pick(nucleus(p, s.top_p, s.top_k), u_draw)
    if fires(draw, history, s.win, s.tau, s.rule):
        return pick(escape(p, draw, s.rule), u_escape), True
    return draw, False


def length_guards(text_len: int, prompt_text_len: int, low: float = 2, high: float = 20) -> tuple[int, int]:
    """(min_len, max_len) in speech tokens. text_len includes the prompt text."""
    new = text_len - prompt_text_len
    return int(new * low), int(new * high)
