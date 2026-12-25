"""Reference for Lab B: stage attribution."""
from __future__ import annotations


def has_evidence(required: frozenset[str], chunks: list) -> bool:
    return bool(required) and required <= {f for c in chunks for f in c.facts}


def earliest_loss(required: frozenset[str], corpus: list, candidates: list, context: list, correct: bool) -> str:
    if correct:
        return "ok"
    if not required:
        return "no_answer"
    for name, chunks in (("absent", corpus), ("not_retrieved", candidates), ("not_selected", context)):
        if not has_evidence(required, [c for c in chunks if c.readable and c.version == c.current_version]):
            return name
    return "not_used"
