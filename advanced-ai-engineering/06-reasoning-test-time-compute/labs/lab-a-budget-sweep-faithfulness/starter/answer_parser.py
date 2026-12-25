"""Final-answer parser. Its contract is part of the experiment: write it down in report.md."""
from __future__ import annotations

MARKER = "Final answer:"


def canonical_number(raw: str) -> str | None:
    """Canonical form of one number, or None if raw is not exactly one number.

    Equal values must map to one string: "1,240", "$1240", "1240.", "1240.0" -> "1240".
    Different values must stay different: "-7" is not "7", "3.5" is not "35".
    "-0" -> "0". Surrounding whitespace is ignored. Words, units and "12 or 13" -> None.
    Never use exponent notation in the output ("100", not "1E+2").
    """
    raise NotImplementedError("HINT: Decide validity first (one number, commas only in thousands positions), then remove what does not change the value.")


def parse_answer(text: str) -> str | None:
    """Canonical answer stated after MARKER, or None.

    - Only the token right after a marker counts. Numbers inside the rationale are not
      answers, even when the rationale was cut before a marker.
    - With several markers, the last one followed by a valid number wins.
    - A marker with nothing (or no number) after it is not an answer.
    """
    raise NotImplementedError("HINT: Look only at what follows each marker. What does a cut rationale contain?")


def split_rationale(text: str) -> str:
    """The text before the first MARKER (all of it when there is no marker)."""
    raise NotImplementedError("HINT: Everything before the first marker.")
