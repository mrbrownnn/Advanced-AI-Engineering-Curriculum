"""Intent checks for query transformations (Lesson 10.3). You write both functions."""
from __future__ import annotations


def changed_constraints(original: str, transformed: str) -> set[str]:
    """Constraints that differ between the two queries. Empty set = intent looks preserved.

    Two kinds of constraint are checked, ignoring letter case:
    - identifiers: whole tokens containing a digit, such as "err-4012", "2024", "v2.1".
      A trailing "?" or "." is punctuation, not part of the token. Report each lost
      identifier AND each one that the transformation invented, in lower case.
    - negation: the words not, no, never, without, and contractions such as "doesn't".
      Report the string "not" if one query is negated and the other is not.
    """
    raise NotImplementedError("HINT: compare in both directions; an invented year is drift too")


def guarded(original: str, transformed: str) -> str:
    """The query to send: `transformed`, or `original` if a constraint changed."""
    raise NotImplementedError("HINT: preserving the original query is a valid route")
