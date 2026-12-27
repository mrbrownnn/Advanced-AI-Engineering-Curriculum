"""Commit policies for a re-decoding loop (Lessons 11.1 and 11.3). Reference."""
from __future__ import annotations

from toy_recognizer import FRAME_S

OVERLAP_GUARD_S = 0.1
MAX_NGRAM = 5


def commit_interval(C, A, n, tc, tn):
    low = A + (n - 1) * C + tc + tn
    return low, low + C / 2, low + C


def drop_committed(words, committed):
    if not committed:
        return list(words)
    last = committed[-1].end
    fresh = [w for w in words if w.start > last - OVERLAP_GUARD_S]
    if fresh and abs(fresh[0].start - last) < 1.0:
        for size in range(1, min(MAX_NGRAM, len(fresh), len(committed)) + 1):
            if [w.text for w in committed[-size:]] == [w.text for w in fresh[:size]]:
                return fresh[size:]
    return fresh


class LocalAgreement2:
    def __init__(self):
        self.committed, self.previous = [], []

    def update(self, hyp, now):
        words = drop_committed(hyp.words, self.committed)
        k = 0
        while k < min(len(words), len(self.previous)) and words[k].text == self.previous[k].text:
            k += 1
        new, self.previous = words[:k], words[k:]
        self.committed += new
        return new, list(self.previous)

    def finish(self, hyp, now):
        new = drop_committed(hyp.words, self.committed)
        self.committed += new
        self.previous = []
        return new


class AlignAtt:
    def __init__(self, threshold_frames, handle_truncation=True):
        self.limit_s = threshold_frames * FRAME_S
        self.handle_truncation = handle_truncation
        self.committed = []

    def update(self, hyp, now):
        words = list(hyp.words)
        if self.handle_truncation and hyp.ends_mid_word:
            words = words[:-1]
        new = []
        for w in drop_committed(words, self.committed):
            if w.attn_s > now - self.limit_s:
                break
            new.append(w)
        self.committed += new
        return new, []

    def finish(self, hyp, now):
        new = drop_committed(hyp.words, self.committed)
        self.committed += new
        return new
