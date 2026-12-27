"""Reference: two definitions of "compression ratio" and a threshold for each (Lesson 6.6). You write this file."""
from __future__ import annotations

import math
import zlib


def bytes_per_id(vocab_size: int) -> int:
    """Whole bytes used to store one token id, by the rule in §06: int(log2(vocab) / 8) + 1."""
    return int(math.log2(vocab_size) / 8) + 1


def token_byte_ratio(ids: list[int], vocab_size: int) -> float:
    """Bytes of the ids over zlib-compressed bytes. Little-endian, bytes_per_id bytes for each id."""
    data = b"".join(i.to_bytes(bytes_per_id(vocab_size), "little") for i in ids)
    return len(data) / len(zlib.compress(data))


def matched_threshold(text_ratios: list[float], token_ratios: list[float], text_threshold: float) -> float:
    """Token-byte threshold that best repeats the decisions `text ratio > text_threshold`.

    The lists are paired, one entry per calibration string. Candidates are the midpoints
    between neighbouring distinct token ratios, plus one value below all and one above all
    (min - 1 and max + 1). Return the candidate with the fewest disagreements. The lowest
    candidate wins a tie, because a missed loop costs more than an extra decode here.
    """
    v = sorted(set(token_ratios))
    candidates = [v[0] - 1] + [(a + b) / 2 for a, b in zip(v, v[1:])] + [v[-1] + 1]
    wrong = lambda c: sum((t > text_threshold) != (k > c) for t, k in zip(text_ratios, token_ratios))
    return min(candidates, key=lambda c: (wrong(c), c))
