"""Score recordings of several hours in blocks.

The exact timeline of a long meeting has many pieces and many speakers. This scorer goes
through the file block by block, so memory stays flat however long the file is. Segments are
not cut at block borders, so no extra collar zones appear. Uses your scoring.py.
"""
from __future__ import annotations

from scoring import best_mapping, score


def blocks(uem, length: float):
    """Split every UEM region into pieces of at most `length` seconds."""
    for start, end in uem:
        while start < end:
            yield start, min(start + length, end)
            start += length


def score_long_file(ref, hyp, uem, block: float = 60.0, **options) -> dict:
    """Same result fields and options as scoring.score."""
    mapping = best_mapping(ref, hyp, uem, **options)          # one mapping for the whole file
    out = {"miss": 0.0, "fa": 0.0, "confusion": 0.0, "total": 0.0}
    for region in blocks(uem, block):
        part = score(ref, hyp, [region], mapping, **options)
        for key in out:
            out[key] += part[key]
    out["der"] = (out["miss"] + out["fa"] + out["confusion"]) / out["total"] if out["total"] else float("nan")
    return out
