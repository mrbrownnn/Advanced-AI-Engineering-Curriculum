"""Mining, masking, filtering, and auditing negatives (Lesson 9.7). Fill the TODOs.

group maps an article id to its duplicate group; an id not in the map is its own group.
"""
from __future__ import annotations

import numpy as np  # noqa: F401


def mine_hard(ranking, known_relevant, group: dict, start: int, n: int) -> list:
    """n hard negatives for one query from an encoder's ranking (best first).

    First drop every article that is known relevant or a duplicate of one. Then skip `start`
    of the remaining articles and take the next n, in ranking order.
    """
    raise NotImplementedError("HINT: a copy of the positive is not a negative")


def candidate_mask(cand_ids, pos, known_relevant: list, group: dict) -> np.ndarray:
    """(B, C) bool mask for info_nce. True = must not act as a negative for that query.

    cand_ids: article id of each column; ids can repeat. pos[i]: positive column of query i.
    known_relevant[i]: ids known relevant for query i. Mask every column whose article is in
    the duplicate group of the positive or of a known relevant article, except column pos[i].
    """
    raise NotImplementedError("HINT: another query's positive can be the same article, in another column")


def percpos_keep(pos_score: float, neg_scores, ratio: float = 0.95) -> list[int]:
    """Indices of the negatives to keep: teacher score strictly below ratio * pos_score.

    Only valid for positive scores on one scale; do not feed it logits.
    """
    raise NotImplementedError("HINT: guided practice, threshold 0.665 for a positive at 0.70")


def audit_by_rank(ranked_negatives: list, is_relevant, edges, per_stratum: int, seed: int) -> list[dict]:
    """Estimate the false-negative rate per rank band from a random sample of labels.

    ranked_negatives[q]: mined ids of query q in rank order. is_relevant(q, id) -> bool is the
    expensive human label; call it only for sampled pairs. edges [0, 5, 20] means the bands
    ranks 1-5 and 6-20. Sample min(per_stratum, pairs in band) pairs without replacement.
    One dict per band: ranks (first, last), population, sampled, false_negatives, rate (None
    if nothing was sampled).
    """
    raise NotImplementedError("HINT: pool the pairs of all queries inside a band, then sample")
