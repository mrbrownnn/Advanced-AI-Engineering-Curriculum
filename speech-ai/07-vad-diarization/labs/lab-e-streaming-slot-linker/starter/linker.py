"""A relabel-only linker for a slot-based streaming diarizer (Lesson 7.5). You write this file.

A Run (see _shared/slotkit.py) has slot, start, end (frames, end exclusive) and a unit vector.
"""
from __future__ import annotations


def link(runs, threshold: float, min_new: int = 0, cannot_link: bool = True) -> list[int]:
    """Give every run a global speaker label. Return labels in the order of `runs`.

    `runs` is sorted by start. Work online: the label of run i depends only on runs 0..i, and
    a label is never changed later.
    - A label's centroid is the sum of (run length * vector) over its runs. Compare by cosine.
    - With cannot_link=True a label is forbidden for a run when an earlier run with that label
      shares at least one frame with it.
    - Take the allowed label with the highest cosine if that is >= threshold.
    - Otherwise open a new label (0, 1, 2, ... in order), with one exception: a run shorter
      than min_new frames takes the best allowed label anyway, if there is one.
    """
    raise NotImplementedError("HINT: for each label keep a vector sum and the runs that carry it.")


def relabel(runs, labels, total: int):
    """Bool [total, number of labels]: the activity after relabeling."""
    raise NotImplementedError("HINT: runs do not change, only the column they are written to.")


def activity_unchanged(before, after) -> bool:
    """True when every frame has the same number of active speakers in both arrays.

    The arrays may have different numbers of columns. This is the condition under which miss
    and false alarm cannot move.
    """
    raise NotImplementedError("HINT: which of the three DER terms look at names, and which only at counts?")
