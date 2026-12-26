"""Provided. The task, the tokens, and a noisy "teacher" that creates the starting policy.

Prompt: three digits. The model writes the inside of an answer box, token by token.
Tokens 0-9 are digits, "," separates numbers, "." is filler (stands for reasoning text, it
has no meaning), "]" closes the box. A response that is not closed after MAX_LEN tokens is
truncated. The correct answer is the single largest digit of the prompt.
"""
from __future__ import annotations

import numpy as np

SYMBOLS = "0123456789,.]"
COMMA, FILLER, CLOSE, VOCAB, MAX_LEN = 10, 11, 12, 13, 12
PROMPTS = [(a, b, c) for a in range(10) for b in range(10) for c in range(10)]


def split_prompts(seed: int = 0, held_out: int = 100):
    """(training prompts, frozen held-out prompts)."""
    order = np.random.default_rng([31, seed]).permutation(len(PROMPTS))
    return [PROMPTS[i] for i in order[held_out:]], [PROMPTS[i] for i in order[:held_out]]


def decode(tokens) -> tuple[str, bool]:
    """(text inside the box, closed). The text never contains the closing bracket."""
    text = "".join(SYMBOLS[t] for t in tokens)
    return (text[:text.index("]")], True) if "]" in text else (text, False)


def teacher(prompt, rng, list_rate: float, accuracy: float = 0.6) -> list[int]:
    """One noisy demonstration. A number is the answer with probability `accuracy`, otherwise a
    random digit. With probability list_rate the box holds two or three numbers."""
    def number():
        return str(max(prompt) if rng.random() < accuracy else int(rng.integers(10)))
    count = int(rng.integers(2, 4)) if rng.random() < list_rate else 1
    text = "." * min(int(rng.geometric(0.4)) - 1, 4) + ",".join(number() for _ in range(count))
    return [SYMBOLS.index(c) for c in text[:MAX_LEN - 1]] + [CLOSE]
