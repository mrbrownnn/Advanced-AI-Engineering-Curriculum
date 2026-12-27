"""PROVIDED. Simulated streaming TTS and links. Read it; do not edit it.

All times are simulated from the arguments. A Chunk covers utterance time
[tau, tau + dur) and reaches the client at `arrival`, in seconds from the start of synthesis;
arrival None means that it never comes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chunk:
    tau: float
    dur: float
    arrival: float | None


def tts_stream(rng, utterance_s, t0=0.15, rho=0.5, chunk_s=0.2, delay_s=0.05, jitter_s=0.0, loss=0.0,
               link="udp", burst=0.0):
    """Chunks of one utterance. The first chunk leaves the server at t0. Each later one takes
    rho * chunk_s more, give or take 30%. Jitter is exponential with mean `jitter_s`. With probability `burst` a chunk
    meets a 200 ms delay. link="tcp": a lost chunk is resent after 200 ms and everything behind it waits."""
    chunks, last, sent = [], 0.0, t0
    for k in range(int(round(utterance_s / chunk_s))):
        tau = k * chunk_s
        sent += rho * chunk_s * float(rng.uniform(0.7, 1.3)) if k else 0.0
        at = sent + delay_s + (float(rng.exponential(jitter_s)) if jitter_s else 0.0)
        at += 0.2 if burst and rng.random() < burst else 0.0
        lost = loss and rng.random() < loss
        if link == "tcp":
            at = last = max(last, at + (0.2 if lost else 0.0))
            lost = False
        chunks.append(Chunk(tau, chunk_s, None if lost else at))
    return chunks


def packets(rng, count, jitter_s, period_s=0.02, delay_s=0.05, drop=()):
    """RTP-like audio packets, one frame each: [(arrival, sequence number)] in arrival order."""
    out = [(n * period_s + delay_s + (float(rng.exponential(jitter_s)) if jitter_s else 0.0), n)
           for n in range(count) if n not in drop]
    return sorted(out)


REPLIES = [
    "Dr. Lee can see you on Monday at nine. Please bring your card and arrive ten minutes early.",
    "Yes. Your order left the warehouse this morning.",
    "The total is 3.50 for each of the four items that you asked me about today. Shall I continue?",
    "I checked the three accounts that you mentioned and found that only the second one is still open. "
    "Do you want to close it?",
    "Turn left after the bridge, then follow the river for about two miles until you see the old mill.",
]
