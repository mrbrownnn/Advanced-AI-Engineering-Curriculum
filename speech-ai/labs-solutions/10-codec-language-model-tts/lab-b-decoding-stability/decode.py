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
    rng = np.random.default_rng(seed)
    low, high = length_guards(text_tokens + prompt_text, prompt_text)
    out = Output(min_len=low, max_len=high, stop="max_len")
    for i in range(high):
        p = session.probs()
        if s.mask_eos and i < low:
            p = np.array(p)
            p[eos] = 0
            p /= p.sum()
        u_draw, u_escape = rng.random(2)
        code, fired = ras_step(p, window(list(prompt_codes), out.codes, s.rule), s, u_draw, u_escape)
        out.fired.append(fired)
        if code == eos:
            out.stop = "eos"
            break
        out.codes.append(code)
        session.push(code)
    return out


def excess_ngrams(heard: list[int], text: list[int], n: int = 2) -> int:
    """How many n-gram occurrences in `heard` are repeats that the text does not ask for.

    An n-gram may occur as often as it does in the text. One that is not in the text may
    occur once: it is an error, but not yet a repetition.
    """
    def grams(x):
        return Counter(tuple(x[i:i + n]) for i in range(len(x) - n + 1))
    want = grams(text)
    return sum(max(0, count - max(1, want[g])) for g, count in grams(heard).items())


def edit_counts(text: list[int], heard: list[int]) -> tuple[int, int, int]:
    """(substitutions, insertions, deletions) of one minimum-edit alignment, text as reference."""
    row = [(j, 0, j, 0) for j in range(len(heard) + 1)]     # cost, sub, ins, del
    for i, r in enumerate(text, 1):
        new = [(i, 0, 0, i)]
        for j, h in enumerate(heard, 1):
            c, s, a, d = row[j - 1]
            options = [(c + (r != h), s + (r != h), a, d)]
            c, s, a, d = new[j - 1]
            options.append((c + 1, s, a + 1, d))
            c, s, a, d = row[j]
            options.append((c + 1, s, a, d + 1))
            new.append(min(options, key=lambda o: o[0]))
        row = new
    return row[-1][1:]
