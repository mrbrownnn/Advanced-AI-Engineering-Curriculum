"""A speculative decoding service with reproducible randomness.

Every random number is a pure function of (seed, request, cycle, slot), so a request can
be replayed after a crash without storing generator state. Slots within a cycle:
0..gamma-1 draft, gamma emit, gamma+1..2*gamma accept. No slot is used twice. Uses your accept_prob and
residual from speculative.py.
"""
from __future__ import annotations

import numpy as np

from speculative import accept_prob, pick, residual


class Service:
    def __init__(self, target, draft, gamma: int, seed: int = 0):
        self.target, self.draft = target, draft        # rows of next-token probabilities, by last token
        self.gamma, self.seed = gamma, seed
        self.proposed = self.accepted = self.committed = self.cycles = 0

    def _uniform(self, request: int, cycle: int, slot: int) -> float:
        return float(np.random.default_rng((self.seed, request, cycle, slot)).random())

    def step(self, request: int, cycle: int, last: int) -> list[int]:
        """Run one cycle after token `last` and return the committed tokens."""
        drafts, state = [], last
        for i in range(self.gamma):
            state = pick(self.draft[state], self._uniform(request, cycle, i))
            drafts.append(state)

        out, state = [], last
        for i, token in enumerate(drafts):
            p, q = self.target[state], self.draft[state]
            if self._uniform(request, cycle, self.gamma + 1 + i) >= accept_prob(p, q, token):
                out.append(pick(residual(p, q), self._uniform(request, cycle, self.gamma)))
                break
            out.append(token)
            state = token
        else:
            out.append(pick(self.target[state], self._uniform(request, cycle, self.gamma)))

        self.cycles += 1
        self.proposed += self.gamma
        self.accepted += len(out) - 1
        self.committed += len(out)
        return out
