"""Claim-level citation audit (Lesson 10.5). You write all five functions.

`entails(passage_ids, claim) -> bool` judges the concatenation of the given passages.
Claim is defined in fixtures/answers.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Counts:
    """Raw counts for one answer. e and s count citations; n, k and m count claims."""
    e: int = 0      # emitted citations that were checked
    s: int = 0      # ... of which supported
    n: int = 0      # support-required claims
    k: int = 0      # ... whose cited evidence entails them
    m: int = 0      # ... carrying at least one citation


def bind_references(text: str, n_docs: int) -> tuple[list[int], list[int]]:
    """Parse numeric references such as [2], [1][3] and [1, 4] (1-based).

    Return (valid, broken): distinct numbers in order of first appearance. A number outside
    1..n_docs is broken. Bracketed text that is not a list of integers is not a reference.
    """
    raise NotImplementedError("HINT: a valid index shows that a document exists, nothing more")


def supported_citations(claim, entails: Callable) -> list[str]:
    """The claim's distinct citations that count as supported, in emitted order.

    Use the multi-citation rule of Lesson 10.5: the citation entails the claim alone, or the
    joint support holds and removing this citation breaks it.
    """
    raise NotImplementedError("HINT: work claims C5 and C6 by hand first")


def score_answer(claims: list, entails: Callable) -> Counts:
    """Counts for one answer. Skip claims that are not support-required, with their citations.

    A repeated citation on one claim counts once. A broken reference is still an emitted
    citation: it is checked, and it is unsupported.
    """
    raise NotImplementedError("HINT: all three ratios must come from the same rows")


def aggregate(counts: list[Counts]) -> dict:
    """{"correctness": {...}, "completeness": {...}, "coverage": {...}}.

    Each inner dict has "micro" (pooled counts), "macro" (mean of per-answer ratios) and
    "excluded" (answers whose denominator is 0, left out of macro). A ratio with a zero
    denominator is None, never 0 or 1.
    """
    raise NotImplementedError("HINT: which count is the denominator of each ratio?")


def agreement(judge: list[bool], human: list[bool]) -> dict:
    """Compare evaluator labels with adjudicated labels of the same items.

    "false_support": share of human-unsupported items the judge calls supported.
    "false_reject":  share of human-supported items the judge calls unsupported.
    "kappa":         Cohen's kappa = (p_o - p_e) / (1 - p_e).
    Any quantity with a zero denominator is None. Raise ValueError on empty or unequal input.
    """
    raise NotImplementedError("HINT: p_e comes from each rater's own share of 'supported'")
