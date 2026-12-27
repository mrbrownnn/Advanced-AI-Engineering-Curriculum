"""Time to first audio and playout delay (Lessons 11.6 and 11.7). Reference."""
from __future__ import annotations

ABBREVIATIONS = {"Dr.", "Mr.", "Mrs.", "Ms.", "St.", "e.g.", "i.e."}


def words_before_start(text, mode, lookahead=2):
    words = text.split()
    if mode == "stream":
        return min(1 + lookahead, len(words))
    for n, w in enumerate(words, 1):
        if w[-1] in ".?!" and w not in ABBREVIATIONS:
            return n
    return len(words)


def ttfa(words, words_per_s, first_chunk_s, transport_s, hold_s):
    return words / words_per_s + first_chunk_s + transport_s + hold_s


def constant_rate_bound(first_chunk_s, rho, utterance_s, jitter_s):
    return first_chunk_s + max(0.0, (rho - 1) * utterance_s) + jitter_s


def arrival_bound(chunks):
    return max(c.arrival - c.tau for c in chunks if c.arrival is not None)


def play(chunks, delay_s):
    clock, underruns, gap, lost = delay_s, 0, 0.0, 0
    for c in chunks:
        if c.arrival is None:
            lost += 1
        elif c.arrival > clock + 1e-9:
            underruns += 1
            gap += c.arrival - clock
            clock = c.arrival
        clock += c.dur
    return {"underruns": underruns, "gap_s": gap, "lost": lost, "end_s": clock}
