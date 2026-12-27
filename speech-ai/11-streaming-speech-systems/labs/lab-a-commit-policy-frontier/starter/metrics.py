"""Stability, accuracy and latency of a streaming transcript. You write the bodies."""
from __future__ import annotations


def align(ref: list[str], hyp: list[str]) -> list[tuple]:
    """Minimum edit distance alignment, in order: (i, j) match or substitution, (i, None)
    deletion, (None, j) insertion. Substitution, deletion and insertion each cost 1."""
    raise NotImplementedError("HINT: fill a cost table, then walk back from its last cell.")


def wer(ref: list[str], hyp: list[str]) -> float:
    """(substitutions + deletions + insertions) / len(ref)."""
    raise NotImplementedError("HINT: count the costly steps of the alignment.")


def revisions(displays: list[list[str]]) -> int:
    """Displayed words that the next display changed or removed.

    `displays` holds the full text on screen after each update. Compare position by position.
    A word that is only added at the end is not a revision.
    """
    raise NotImplementedError("HINT: README Lesson 11.3 counts 'the cat' -> 'the cap sat' as one.")


def commit_latencies(speech, commits) -> list[float]:
    """Seconds from each word's true end to its commit, for correctly recognised words only.

    speech: list[Word] (truth). commits: list[(Word, time)]. Use the alignment of the texts:
    the times inside committed words are noisy estimates and must not be used.
    """
    raise NotImplementedError("HINT: which clock reading belongs to the truth, and which to the display?")
