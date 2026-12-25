"""Provided. Runs the toy models through your verify() and records every cycle.

Batching model: `batch` requests advance in lockstep, each cycle takes the batch's
time, and each request commits its own tokens. Times come from toy_lm.Times.
"""
from __future__ import annotations

import numpy as np

from ledger import Cycle
from speculative import pick, verify


def generate(target, draft, gamma: int, max_new: int, times, batch: int, prompt: int, seed: int = 0):
    """One request. Returns (tokens, [Cycle]). Tokens beyond max_new are not delivered,
    so they are not counted as committed."""
    rng = np.random.default_rng((seed, prompt, gamma))
    last, tokens, cycles = int(rng.integers(len(target))), [], []
    while len(tokens) < max_new:
        drafts, states = [], [last]
        for _ in range(gamma):
            drafts.append(pick(draft[states[-1]].tolist(), rng.random()))
            states.append(drafts[-1])
        out, n = verify(drafts, [target[s].tolist() for s in states],
                        [draft[s].tolist() for s in states[:-1]], rng.random(gamma).tolist(), rng.random())
        delivered = out[: max_new - len(tokens)]
        tokens += delivered
        last = out[-1]
        cycles.append(Cycle(prompt, gamma, n, len(delivered), times.draft(gamma, batch),
                            times.verify(gamma, batch), times.bookkeeping))
    return tokens, cycles
