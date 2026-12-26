"""Reference: mining, masking, positive-aware filtering, and a label audit by rank."""
from __future__ import annotations

import numpy as np


def mine_hard(ranking, known_relevant, group: dict, start: int, n: int) -> list:
    bad = {group.get(d, d) for d in known_relevant}
    return [d for d in ranking if group.get(d, d) not in bad][start:start + n]


def candidate_mask(cand_ids, pos, known_relevant: list, group: dict) -> np.ndarray:
    M = np.zeros((len(pos), len(cand_ids)), bool)
    for i, p in enumerate(pos):
        bad = {group.get(d, d) for d in known_relevant[i]} | {group.get(cand_ids[p], cand_ids[p])}
        for j, d in enumerate(cand_ids):
            M[i, j] = j != p and group.get(d, d) in bad
    return M


def percpos_keep(pos_score: float, neg_scores, ratio: float = 0.95) -> list[int]:
    return [i for i, s in enumerate(neg_scores) if s < ratio * pos_score]


def audit_by_rank(ranked_negatives: list, is_relevant, edges, per_stratum: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for lo, hi in zip(edges, edges[1:]):
        pairs = [(q, d) for q, docs in enumerate(ranked_negatives) for d in docs[lo:hi]]
        take = rng.choice(len(pairs), min(per_stratum, len(pairs)), replace=False) if pairs else []
        bad = sum(bool(is_relevant(*pairs[i])) for i in take)
        out.append({"ranks": (lo + 1, hi), "population": len(pairs), "sampled": len(take), "false_negatives": bad,
                    "rate": bad / len(take) if len(take) else None})
    return out
