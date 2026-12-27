"""Endpointing with a silence timeout (Lesson 11.5). Reference."""
from __future__ import annotations


def end_latency(timeout_s, frame_s, final_s):
    return timeout_s + frame_s + final_s


class Endpointer:
    def __init__(self, timeout_s, frame_s):
        self.timeout_s, self.frame_s = timeout_s, frame_s
        self.in_turn, self.silent = False, 0

    def step(self, is_speech):
        if is_speech:
            self.in_turn, self.silent = True, 0
            return False
        if not self.in_turn:
            return False
        self.silent += 1
        if (self.silent - 1) * self.frame_s < self.timeout_s - 1e-9:
            return False
        self.in_turn, self.silent = False, 0
        return True


def endpoint_times(flags, timeout_s, frame_s):
    e = Endpointer(timeout_s, frame_s)
    return [(i + 1) * frame_s for i, speech in enumerate(flags) if e.step(bool(speech))]


def score_turns(endpoints, turns):
    cut, latencies = 0, []
    for k, (start, end) in enumerate(turns):
        following = turns[k + 1][0] if k + 1 < len(turns) else float("inf")
        cut += any(start <= e < end for e in endpoints)
        after = [e for e in endpoints if end <= e < following]
        latencies.append(after[0] - end if after else None)
    found = [x for x in latencies if x is not None]
    return {"cutoff_rate": cut / len(turns), "latencies": found, "missed_rate": 1 - len(found) / len(turns)}
