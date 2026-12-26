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

from dataclasses import replace

import numpy as np

from retrieval import SYNONYMS, VOCAB, Request, manifest

NAMES = ("MR-K", "MR-PERM", "MR-QORDER", "MR-RENAME", "MR-GROW", "MR-SYN")
NOT_APPLICABLE, PASS, VIOLATION = "NOT_APPLICABLE", "PASS", "VIOLATION"

# One card per name: {"kind": "invariance" | "directional" | "equivariant",
#                     "sound": bool, "preconditions": [str, ...], "why": str}
def _card(kind, sound, why, *preconditions):
    return {"kind": kind, "sound": sound, "why": why, "preconditions": list(preconditions)}


_SAME = "same scorer version and tie-break, exact mode"
CARDS: dict[str, dict] = {
    "MR-K": _card("directional", True, "top-k is a prefix of one total order, so the hit set only grows",
                  _SAME, "same query, corpus, relevant set; k' >= k"),
    "MR-PERM": _card("invariance", True, "scores ignore order and ties break by id", _SAME, "same documents"),
    "MR-QORDER": _card("invariance", True, "the score is a sum over the term set", _SAME, "same term multiset"),
    "MR-RENAME": _card("equivariant", True, "ids matter only through their sort order", _SAME,
                       "order-preserving bijection of ids, relevant set renamed too"),
    "MR-GROW": _card("directional", False, "new documents take slots and change IDF", "same corpus (violated)"),
    "MR-SYN": _card("invariance", False, "a lexical scorer treats the synonym as another term",
                    "same query terms (violated)"),
}


def _renaming(req: Request, prefix: str) -> dict:
    return {old: f"{prefix}{n:04d}" for n, old in enumerate(sorted(i for i, _ in req.docs))}


def _mapping(src: Request, fol: Request) -> dict | None:
    """The only order-preserving map between the two id sets, or None."""
    a, b = sorted(i for i, _ in src.docs), sorted(i for i, _ in fol.docs)
    return dict(zip(a, b)) if len(a) == len(b) else None


def recall_at_k(ranking, relevant, k: int) -> float:
    """|relevant in the first k| / |relevant|. ValueError if relevant is empty."""
    if not relevant:
        raise ValueError("empty relevance set")
    return len(set(ranking[:k]) & set(relevant)) / len(relevant)


def check_mr_k(src: dict, fol: dict) -> tuple[str, list[str]]:
    """MR-K on two recorded runs (manifest fields plus "ranking").

    Returns (verdict, notes). NOT_APPLICABLE notes name every failed precondition
    and contain the manifest field name. For applicable pairs the notes contain
    "nested_prefix=True" or "nested_prefix=False" as a diagnostic.
    """
    problems = [f"{f} differs" for f in ("query", "corpus_hash", "scorer_version", "tie_break")
                if src[f] != fol[f]]
    if src["mode"] != "exact" or fol["mode"] != "exact":
        problems.append("mode is not exact")
    if not src["relevant"] or src["relevant"] != fol["relevant"]:
        problems.append("relevant set is empty or differs")
    if fol["k"] < src["k"]:
        problems.append("k decreased")
    if problems:
        return NOT_APPLICABLE, problems
    nested = fol["ranking"][:src["k"]] == src["ranking"][:src["k"]]
    ok = recall_at_k(fol["ranking"], fol["relevant"], fol["k"]) >= recall_at_k(src["ranking"], src["relevant"], src["k"])
    return PASS if ok else VIOLATION, [f"nested_prefix={nested}"]


def followup(name: str, src: Request, rng: np.random.Generator) -> Request:
    """Apply the relation's transformation to src.

    MR-K: k + 1..3. MR-GROW: add 1..20 documents with new ids (terms may or may
    not include query terms), relevant unchanged. MR-SYN: retrieval.SYNONYMS.
    """
    if name == "MR-K":
        return replace(src, k=src.k + int(rng.integers(1, 4)))
    if name == "MR-PERM":
        return replace(src, docs=tuple(src.docs[i] for i in rng.permutation(len(src.docs))))
    if name == "MR-QORDER":
        return replace(src, query=tuple(src.query[i] for i in rng.permutation(len(src.query))))
    if name == "MR-RENAME":
        names = _renaming(src, "r")
        return replace(src, docs=tuple((names[i], t) for i, t in src.docs),
                       relevant=frozenset(names[i] for i in src.relevant))
    if name == "MR-GROW":
        added = []
        term = src.query[int(rng.integers(len(src.query)))]
        for j in range(int(rng.integers(1, 21))):
            extra = rng.choice(VOCAB, size=int(rng.integers(1, 3)), replace=False).tolist()
            added.append((f"x{j:03d}", tuple(sorted(set(extra) | ({term} if rng.random() < 0.7 else set())))))
        return replace(src, docs=src.docs + tuple(added))
    if name == "MR-SYN":
        query = list(src.query)
        i = int(rng.integers(len(query)))
        query[i] = SYNONYMS[query[i]]
        return replace(src, query=tuple(query))
    raise KeyError(name)


def validate(name: str, src: Request, fol: Request) -> list[str]:
    """R_i: a list of failed preconditions ([] = holds). Inputs only; never call search."""
    a, b = manifest(src), manifest(fol)
    if name not in NAMES:
        raise KeyError(name)
    problems = [f"{f} differs" for f in ("scorer_version", "tie_break") if a[f] != b[f]]
    if a["mode"] != "exact" or b["mode"] != "exact":
        problems.append("mode is not exact")
    if name == "MR-QORDER":
        if sorted(src.query) != sorted(fol.query):
            problems.append("query terms differ")
    elif src.query != fol.query:
        problems.append("query differs")
    if name == "MR-K":
        if fol.k < src.k:
            problems.append("k decreased")
    elif src.k != fol.k:
        problems.append("k differs")
    if name == "MR-RENAME":
        names = _mapping(src, fol)
        same = names is not None and sorted((names[i], t) for i, t in src.docs) == sorted(fol.docs)
        if not same or {names[i] for i in src.relevant} != fol.relevant:
            problems.append("not an order-preserving renaming of the same corpus and relevant set")
    else:
        if a["corpus_hash"] != b["corpus_hash"]:
            problems.append("corpus_hash differs")
        if not src.relevant or src.relevant != fol.relevant:
            problems.append("relevant set is empty or differs")
    return problems


def output_holds(name: str, src: Request, fol: Request, src_ranking: list, fol_ranking: list) -> bool:
    """R_o: does the pair of outputs satisfy the relation?"""
    if name in ("MR-K", "MR-GROW"):
        return recall_at_k(fol_ranking, fol.relevant, fol.k) >= recall_at_k(src_ranking, src.relevant, src.k)
    if name == "MR-RENAME":
        names = _mapping(src, fol)
        return [names[i] for i in src_ranking] == list(fol_ranking)
    return list(src_ranking) == list(fol_ranking)


def adjudicate(name: str, src: Request, fol: Request, execute, validate_inputs: bool = True) -> tuple[str, list[str]]:
    """NOT_APPLICABLE, PASS or VIOLATION.

    execute(request) returns a ranking. With validate_inputs=True, do not execute
    anything when R_i fails. validate_inputs=False is the naive checker, kept to
    count the false positives the validator prevents.
    """
    if validate_inputs:
        problems = validate(name, src, fol)
        if problems:
            return NOT_APPLICABLE, problems
    ok = output_holds(name, src, fol, execute(src), execute(fol))
    return (PASS, []) if ok else (VIOLATION, [f"{name} output relation broken"])
