"""Reference: leakage checks, Hole@k, and judgment expansion."""
from __future__ import annotations


def _norm(text: str) -> str:
    return " ".join(sorted(text.lower().split()))


def split_violations(train: list[dict], test: list[dict], used_for_tuning) -> list[str]:
    test_ids, test_text = {q["id"] for q in test}, {_norm(q["text"]) for q in test}
    out = []
    if any(q["id"] in test_ids for q in train):
        out.append("shared query id")
    if any(_norm(q["text"]) in test_text for q in train):
        out.append("duplicate query text")
    if test_ids & set(used_for_tuning):
        out.append("test judgments used for tuning")
    return out


def hole_at_k(ranking, judged, k: int):
    top = ranking[:k]
    return sum(d not in judged for d in top) / len(top) if top else None


def expand_judgments(pool: dict, runs: list[dict], adjudicate, k: int) -> dict:
    out = {}
    for q, old in pool.items():
        out[q] = dict(old)
        for run in runs:
            for d in run[q][:k]:
                if d not in out[q]:
                    out[q][d] = adjudicate(q, d)
    return out
