"""Reference for Lab B: intent checks."""
from __future__ import annotations

from world import words

NEGATIONS = {"not", "no", "never", "without"}


def _parts(query: str) -> tuple[set[str], bool]:
    ws = words(query.replace("\u2019", "'"))
    return {w for w in ws if any(c.isdigit() for c in w)}, any(w in NEGATIONS or w.endswith("n't") for w in ws)


def changed_constraints(original: str, transformed: str) -> set[str]:
    (ids_a, neg_a), (ids_b, neg_b) = _parts(original), _parts(transformed)
    return (ids_a ^ ids_b) | ({"not"} if neg_a != neg_b else set())


def guarded(original: str, transformed: str) -> str:
    return original if changed_constraints(original, transformed) else transformed
