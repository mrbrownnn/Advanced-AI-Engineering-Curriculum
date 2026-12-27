"""A streaming serving path: same sampler and guards as the reference loop, output in packets.

Clients receive PACKET codes at a time, so the first audio can start before the sentence is
finished. Uses your functions from sampling.py. Randomness is consumed exactly as in
decode.generate, so one seed gives one utterance on either path.
"""
from __future__ import annotations

import numpy as np

from sampling import Sampler, length_guards, ras_step

PACKET = 15


class StreamingEngine:
    def __init__(self, sampler: Sampler, eos: int):
        self.sampler, self.eos = sampler, eos
        self.steps = self.fired = self.max_len_hits = 0

    def stream(self, session, text_tokens: int, seed: int):
        """Yield lists of codes. The last packet may be shorter."""
        rng = np.random.default_rng(seed)
        low, high = length_guards(text_tokens, 0)
        packet: list[int] = []
        recent: list[int] = []
        for i in range(high):
            p = session.probs()
            if self.sampler.mask_eos and i < low:
                p = np.array(p)
                p[self.eos] = 0
                p /= p.sum()
            u_draw, u_escape = rng.random(2)
            code, fired = ras_step(p, recent, self.sampler, u_draw, u_escape)
            self.steps += 1
            self.fired += fired
            if code == self.eos:
                break
            session.push(code)
            packet.append(code)
            recent = (recent + [code])[-self.sampler.win:]
            if len(packet) == PACKET:
                yield packet
                packet = []
        else:
            self.max_len_hits += 1
        if packet:
            yield packet
