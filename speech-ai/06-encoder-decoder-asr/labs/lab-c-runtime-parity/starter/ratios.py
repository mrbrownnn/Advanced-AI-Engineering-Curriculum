"""two definitions of "compression ratio" and a threshold for each (Lesson 6.6). You write this file."""
from __future__ import annotations

import math
import zlib


def bytes_per_id(vocab_size: int) -> int:
    """Whole bytes used to store one token id, by the rule in §06: int(log2(vocab) / 8) + 1."""
    raise NotImplementedError("HINT: The arithmetic check in §06 has this line.")


def token_byte_ratio(ids: list[int], vocab_size: int) -> float:
    """Bytes of the ids over zlib-compressed bytes. Little-endian, bytes_per_id bytes for each id."""
    raise NotImplementedError("HINT: Same formula as for text, but over a different byte string.")


def matched_threshold(text_ratios: list[float], token_ratios: list[float], text_threshold: float) -> float:
    """Token-byte threshold that best repeats the decisions `text ratio > text_threshold`.

    The lists are paired, one entry per calibration string. Candidates are the midpoints
    between neighbouring distinct token ratios, plus one value below all and one above all
    (min - 1 and max + 1). Return the candidate with the fewest disagreements. The lowest
    candidate wins a tie, because a missed loop costs more than an extra decode here.
    """
    raise NotImplementedError("HINT: Count disagreements for every candidate. Two kinds of error count the same.")
