"""Where was the evidence lost? (Lessons 10.1 and 10.5). You write both functions."""
from __future__ import annotations


def has_evidence(required: frozenset[str], chunks: list) -> bool:
    """True if the chunks together state every required fact. False if `required` is empty."""
    raise NotImplementedError("HINT: two passages can be jointly sufficient")


def earliest_loss(required: frozenset[str], corpus: list, candidates: list, context: list, correct: bool) -> str:
    """Name the earliest stage at which the answer was lost.

    "ok"            the answer is correct
    "no_answer"     nothing is required and the answer is wrong (it should have abstained)
    "absent"        readable, current corpus chunks do not state the required facts
    "not_retrieved" the corpus does, the candidates do not
    "not_selected"  the candidates do, the context does not
    "not_used"      the context does, yet the answer is wrong
    Only readable chunks of a current version count as evidence at any stage.
    """
    raise NotImplementedError("HINT: check the stages in pipeline order and stop at the first failure")
