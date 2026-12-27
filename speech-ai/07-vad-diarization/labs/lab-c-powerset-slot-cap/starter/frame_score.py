"""Frame errors by overlap depth (Lessons 7.5 and 7.7). You write this file. Numpy only.

ref is bool [batch, time, S], hyp is bool [batch, time, K]. S and K may differ.
"""
from __future__ import annotations


def frame_errors(ref, hyp) -> dict:
    """{"miss", "fa", "confusion", "depth"}: integer arrays [batch, time], in speakers per frame.

    Per chunk, map slots to reference speakers one to one so that the number of jointly
    active frames is largest. Per frame, with counts N_ref, N_hyp and N_correct (mapped pairs
    that are both active):
        miss = max(0, N_ref - N_hyp), fa = max(0, N_hyp - N_ref),
        confusion = min(N_ref, N_hyp) - N_correct, depth = N_ref.
    """
    raise NotImplementedError("HINT: the co-activity table of one chunk is ref.T @ hyp.")


def der(errors: dict, frames=None) -> float:
    """(miss + fa + confusion) / reference speaker frames, over the frames where the bool mask is True."""
    raise NotImplementedError("HINT: a frame with two speakers counts twice below the line.")


def miss_floor(depth, m: int) -> int:
    """Speaker frames that any model with at most m speakers per frame must miss."""
    raise NotImplementedError("HINT: Lesson 7.5, guided practice (b).")
