"""Answer normalization and vote rules (Lesson 6.2). None means "no valid answer"."""
from __future__ import annotations


def normalize(text: str) -> str | None:
    """Canonical string of one numeric answer, or None if it cannot be parsed.

    Must merge equal values: "1,024", " 1024 ", "1024.0", "$1,024", "2048/2" -> "1024".
    A non-integer becomes a reduced fraction: "0.5", "1/2", "2/4", "50%" -> "1/2".
    Must NOT merge different values: "-7"/"7", "3.5"/"35", "5"/"5%".
    Words, empty text, a zero denominator, and text with two numbers -> None.
    """
    raise NotImplementedError("HINT: Try fractions.Fraction. List which strings must merge and which must not before you code.")


def plurality(answers: list[str | None], tie: str = "wrong") -> str | None:
    """The answer with the most votes.

    None entries (invalid parses) never receive votes. With no valid answer return None.
    tie="wrong": return None when two or more answers share the top count.
    tie="first": return the tied answer that appeared first. Any other tie -> ValueError.
    """
    raise NotImplementedError("HINT: Count valid answers, find the top count, then ask how many answers reach it.")


def strict_majority(answers: list[str | None]) -> str | None:
    """The answer given by MORE than half of all candidates, invalid ones included; else None."""
    raise NotImplementedError("HINT: More than half of all seats, and invalid candidates hold seats.")
