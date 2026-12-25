"""Claim-level citation audit (Lesson 10.5). Reference.

`entails(passage_ids, claim) -> bool` judges the concatenation of the given passages.
Claim is defined in fixtures/answers.py.
"""
from __future__ import annotations

import re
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
    found = [int(x) for group in re.findall(r"\[(\s*\d+(?:\s*,\s*\d+)*\s*)\]", text) for x in group.split(",")]
    found = list(dict.fromkeys(found))
    return [x for x in found if 1 <= x <= n_docs], [x for x in found if not 1 <= x <= n_docs]


def supported_citations(claim, entails: Callable) -> list[str]:
    cites = list(dict.fromkeys(claim.citations))
    joint = bool(cites) and entails(cites, claim)
    return [c for c in cites
            if entails([c], claim) or (joint and not entails([x for x in cites if x != c], claim))]


def score_answer(claims: list, entails: Callable) -> Counts:
    e = s = n = k = m = 0
    for claim in claims:
        if not claim.support_required:
            continue
        cites = list(dict.fromkeys(claim.citations))
        n += 1
        m += bool(cites)
        e += len(cites)
        s += len(supported_citations(claim, entails))
        k += bool(cites) and entails(cites, claim)
    return Counts(e, s, n, k, m)


def aggregate(counts: list[Counts]) -> dict:
    out = {}
    for name, top, bottom in (("correctness", "s", "e"), ("completeness", "k", "n"), ("coverage", "m", "n")):
        pairs = [(getattr(c, top), getattr(c, bottom)) for c in counts]
        used = [(a, b) for a, b in pairs if b]
        out[name] = {"micro": sum(a for a, _ in used) / sum(b for _, b in used) if used else None,
                     "macro": sum(a / b for a, b in used) / len(used) if used else None,
                     "excluded": len(pairs) - len(used)}
    return out


def agreement(judge: list[bool], human: list[bool]) -> dict:
    if not human or len(judge) != len(human):
        raise ValueError("need equal, non-empty label lists")
    n, yes = len(human), sum(human)
    fs = sum(j and not h for j, h in zip(judge, human))
    fr = sum(h and not j for j, h in zip(judge, human))
    p_j, p_h = sum(judge) / n, yes / n
    p_e = p_j * p_h + (1 - p_j) * (1 - p_h)
    return {"false_support": fs / (n - yes) if n > yes else None,
            "false_reject": fr / yes if yes else None,
            "kappa": (1 - (fs + fr) / n - p_e) / (1 - p_e) if p_e < 1 else None}
