"""Commit policies for a re-decoding loop (Lessons 11.1 and 11.3). You write the bodies.

All times are seconds on the recording's clock. A `Word` has start, end, text and attn_s.
A policy object lives for one stream. `run_stream` calls:

    update(hyp, now) -> (new, tail)   new: words committed by this update, in order
                                      tail: words shown to the user but still unstable
    finish(hyp, now) -> new           speech has ended: commit everything not yet committed

Committed words never change afterwards.
"""
from __future__ import annotations

from toy_recognizer import FRAME_S

OVERLAP_GUARD_S = 0.1
MAX_NGRAM = 5


def commit_interval(C: float, A: float, n: int, tc: float, tn: float) -> tuple[float, float, float]:
    """(best, mean, worst) latency from the END OF THE WORD to its commit; word ends uniform in a chunk."""
    raise NotImplementedError("HINT: Lesson 11.1. Which terms are there even if the word ends on a boundary?")


def drop_committed(words, committed) -> list:
    """The words of a new hypothesis that are not committed yet.

    1. Keep only words that start later than (end of last committed word - OVERLAP_GUARD_S).
    2. Word times are noisy, so a committed word can pass step 1. If the first kept word starts
       within 1 s of the last committed end, look for the smallest size in 1..MAX_NGRAM for which
       the last `size` committed texts equal the first `size` kept texts, and drop those.
    With nothing committed, return all words.
    """
    raise NotImplementedError("HINT: one filter on time, then one comparison of texts at the seam.")


class LocalAgreement2:
    """Commit the longest common prefix (by text) of the last two uncommitted hypotheses.

    The committed words take their times from the newer hypothesis. The tail is the rest of
    the newer hypothesis.
    """

    def __init__(self):
        raise NotImplementedError("HINT: what must survive from one update to the next?")

    def update(self, hyp, now):
        raise NotImplementedError("HINT: compare after drop_committed, not before. Stop at the first mismatch.")

    def finish(self, hyp, now):
        raise NotImplementedError("HINT: no later update will confirm anything.")


class AlignAtt:
    """Commit words in order until one has its attention peak later than
    now - threshold_frames * FRAME_S. Commits at once; the tail is always empty.

    handle_truncation: when the detector says that the buffer ends inside a word, the last
    word of the hypothesis is not a candidate in this update.
    """

    def __init__(self, threshold_frames: int, handle_truncation: bool = True):
        raise NotImplementedError("HINT: keep the threshold in one unit.")

    def update(self, hyp, now):
        raise NotImplementedError("HINT: stop at the first word that looks too close to the end; do not skip it.")

    def finish(self, hyp, now):
        raise NotImplementedError("HINT: the threshold guards against audio that is still to come.")
