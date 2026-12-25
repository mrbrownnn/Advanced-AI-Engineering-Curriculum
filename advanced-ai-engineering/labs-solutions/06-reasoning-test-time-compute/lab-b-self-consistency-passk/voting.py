"""Answer normalization and vote rules (Lesson 6.2). None means "no valid answer"."""
from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction


def normalize(text: str) -> str | None:
    """Canonical string of one numeric answer, or None if it cannot be parsed.

    Must merge equal values: "1,024", " 1024 ", "1024.0", "$1,024", "2048/2" -> "1024".
    A non-integer becomes a reduced fraction: "0.5", "1/2", "2/4", "50%" -> "1/2".
    Must NOT merge different values: "-7"/"7", "3.5"/"35", "5"/"5%".
    Words, empty text, a zero denominator, and text with two numbers -> None.
    """
    s = text.strip().replace("$", "")
    if re.search(r"\d\s+\d", s):
        return None
    if re.search(r",", s) and not re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?%?", s):
        return None
    s = s.replace(",", "")
    percent = s.endswith("%")
    s = s[:-1] if percent else s
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?|[+-]?\d+/\d+", s):
        return None
    try:
        v = Fraction(s)
    except ZeroDivisionError:
        return None
    return str(v / 100 if percent else v)


def plurality(answers: list[str | None], tie: str = "wrong") -> str | None:
    """The answer with the most votes.

    None entries (invalid parses) never receive votes. With no valid answer return None.
    tie="wrong": return None when two or more answers share the top count.
    tie="first": return the tied answer that appeared first. Any other tie -> ValueError.
    """
    if tie not in ("wrong", "first"):
        raise ValueError(tie)
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    top = max(counts.values())
    winners = [a for a, c in counts.items() if c == top]
    return winners[0] if len(winners) == 1 or tie == "first" else None


def strict_majority(answers: list[str | None]) -> str | None:
    """The answer given by MORE than half of all candidates, invalid ones included; else None."""
    counts = Counter(a for a in answers if a is not None)
    for a, c in counts.items():
        if 2 * c > len(answers):
            return a
    return None
