"""Metamorphic relations for the retriever in fixtures/retrieval.py. You write this.

Six relations, by name:
    MR-K       same ranking, larger k: recall@k does not fall            (directional)
    MR-PERM    documents inserted in another order: same ranking         (invariance)
    MR-QORDER  query terms in another order: same ranking                (invariance)
    MR-RENAME  doc ids renamed, keeping their sort order: the ranking is
               renamed the same way                                      (equivariant)
    MR-GROW    documents added: recall@k does not fall
    MR-SYN     one query term replaced by its synonym: same ranking

For each you decide whether it is a sound relation for THIS system. A validator
reads inputs and run configuration only, never outputs. An unsound relation must
end NOT_APPLICABLE on its own follow-ups, with a stated reason.
"""
from __future__ import annotations

import numpy as np

from retrieval import Request

NAMES = ("MR-K", "MR-PERM", "MR-QORDER", "MR-RENAME", "MR-GROW", "MR-SYN")
NOT_APPLICABLE, PASS, VIOLATION = "NOT_APPLICABLE", "PASS", "VIOLATION"

# One card per name: {"kind": "invariance" | "directional" | "equivariant",
#                     "sound": bool, "preconditions": [str, ...], "why": str}
CARDS: dict[str, dict] = {}


def recall_at_k(ranking, relevant, k: int) -> float:
    """|relevant in the first k| / |relevant|. ValueError if relevant is empty."""
    raise NotImplementedError("HINT: Lesson 16.3")


def check_mr_k(src: dict, fol: dict) -> tuple[str, list[str]]:
    """MR-K on two recorded runs (manifest fields plus "ranking").

    Returns (verdict, notes). NOT_APPLICABLE notes name every failed precondition
    and contain the manifest field name. For applicable pairs the notes contain
    "nested_prefix=True" or "nested_prefix=False" as a diagnostic.
    """
    raise NotImplementedError("HINT: all preconditions read the manifest; the outputs come after")


def followup(name: str, src: Request, rng: np.random.Generator) -> Request:
    """Apply the relation's transformation to src.

    MR-K: k + 1..3. MR-GROW: add 1..20 documents with new ids (terms may or may
    not include query terms), relevant unchanged. MR-SYN: retrieval.SYNONYMS.
    """
    raise NotImplementedError("HINT: dataclasses.replace; keep relevant consistent with the new ids")


def validate(name: str, src: Request, fol: Request) -> list[str]:
    """R_i: a list of failed preconditions ([] = holds). Inputs only; never call search."""
    raise NotImplementedError("HINT: compare manifests first, then what this relation allows to differ")


def output_holds(name: str, src: Request, fol: Request, src_ranking: list, fol_ranking: list) -> bool:
    """R_o: does the pair of outputs satisfy the relation?"""
    raise NotImplementedError("HINT: for MR-RENAME, translate the source ranking before comparing")


def adjudicate(name: str, src: Request, fol: Request, execute, validate_inputs: bool = True) -> tuple[str, list[str]]:
    """NOT_APPLICABLE, PASS or VIOLATION.

    execute(request) returns a ranking. With validate_inputs=True, do not execute
    anything when R_i fails. validate_inputs=False is the naive checker, kept to
    count the false positives the validator prevents.
    """
    raise NotImplementedError("HINT: two stages, in this order")
