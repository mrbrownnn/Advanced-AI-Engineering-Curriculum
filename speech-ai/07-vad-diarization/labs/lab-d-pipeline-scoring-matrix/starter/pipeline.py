"""The chunk grid and the reconstruction of a hybrid pipeline (Lesson 7.6). You write this file.

Times are in frames. A chunked array is [chunks, chunk frames, ...]; chunk c covers frames
starts[c] .. starts[c] + chunk frames - 1.
"""
from __future__ import annotations


def chunk_starts(total: int, size: int, hop: int) -> list[int]:
    """First frame of every chunk. Complete chunks only, as in Lesson 7.6.

    One exception so that no audio is lost: when the last complete chunk ends before `total`
    (or total < size), add one more chunk at the next hop. It may run past the end.
    """
    raise NotImplementedError("HINT: count the complete chunks with the formula, then look at what is left.")


def overlap_add(chunked, starts, total: int):
    """[total, ...] float: for every frame, the mean over the chunks that cover it. Uncovered frames are 0."""
    raise NotImplementedError("HINT: a sum array and a counter array. Mind the last chunk.")


def speaker_count(local, starts, total: int):
    """[total] int: active local slots per chunk frame, averaged over chunks, rounded half up."""
    raise NotImplementedError("HINT: slot 0 means different people in different chunks. Can you average before you count?")


def reconstruct(scores, count):
    """Bool [total, clusters]: in each frame the count[t] clusters with the highest score.

    scores is [total, clusters]. Never activate a cluster whose score is 0. Lower index first on a tie.
    """
    raise NotImplementedError("HINT: rank the clusters inside each frame.")
