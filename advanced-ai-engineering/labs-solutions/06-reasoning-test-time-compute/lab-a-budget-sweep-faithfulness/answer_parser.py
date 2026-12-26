"""Final-answer parser. Its contract is part of the experiment: write it down in report.md."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

MARKER = "Final answer:"


def canonical_number(raw: str) -> str | None:
    """Canonical form of one number, or None if raw is not exactly one number.

    Equal values must map to one string: "1,240", "$1240", "1240.", "1240.0" -> "1240".
    Different values must stay different: "-7" is not "7", "3.5" is not "35".
    "-0" -> "0". Surrounding whitespace is ignored. Words, units and "12 or 13" -> None.
    Never use exponent notation in the output ("100", not "1E+2").
    """
    s = raw.strip().rstrip(".").replace("$", "")
    if not re.fullmatch(r"[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?", s):
        return None
    try:
        d = Decimal(s.replace(",", ""))
    except InvalidOperation:
        return None
    out = format(d, "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return "0" if out in ("-0", "+0") else out


def parse_answer(text: str) -> str | None:
    """Canonical answer stated after MARKER, or None.

    - Only the token right after a marker counts. Numbers inside the rationale are not
      answers, even when the rationale was cut before a marker.
    - With several markers, the last one followed by a valid number wins.
    - A marker with nothing (or no number) after it is not an answer.
    """
    found = None
    for tail in text.split(MARKER)[1:]:
        words = tail.split()
        value = canonical_number(words[0]) if words else None
        found = value if value is not None else found
    return found


def split_rationale(text: str) -> str:
    """The text before the first MARKER (all of it when there is no marker)."""
    return text.split(MARKER)[0]
