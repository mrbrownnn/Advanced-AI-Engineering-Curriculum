"""Reference: clusters and leak-resistant splits (Lesson 8.4)."""
from __future__ import annotations


def cluster(ids, pairs) -> dict[str, str]:
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def split_rows(rows, cutoff: float | None = None, held_out=None) -> tuple[list[int], list[int], list[int]]:
    train, test, dropped = [], [], []
    for i, r in enumerate(rows):
        late = None if cutoff is None else r["t"] >= cutoff
        out = None if held_out is None else r["entity"] in held_out
        votes = {v for v in (late, out) if v is not None}
        if not votes:
            raise ValueError("give a cutoff, held_out entities, or both")
        (dropped if len(votes) == 2 else test if votes == {True} else train).append(i)
    return train, test, dropped


def audit_split(rows, train, test, cluster_of=None) -> dict:
    ent = {rows[i]["entity"] for i in train} & {rows[i]["entity"] for i in test}
    newest = max((rows[i]["t"] for i in train), default=float("-inf"))
    out = {"shared_rows": len(set(train) & set(test)), "shared_entities": len(ent),
           "test_rows_before_train_end": sum(rows[i]["t"] <= newest for i in test)}
    if cluster_of is not None:
        out["shared_clusters"] = len({cluster_of[i] for i in train} & {cluster_of[i] for i in test})
    return out
