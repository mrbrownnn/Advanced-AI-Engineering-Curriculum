"""Meaning clusters and entropy over sampled answers (Lesson 7.4).

An equivalence judge is any function judge(a, b) -> bool on two answer strings.
The judge is part of the measurement: change it and the entropy changes.
"""
from __future__ import annotations

import math


def normalize(text: str, carriers: list[str], aliases: dict[str, str]) -> str:
    """Reduce one answer string to the thing it names.

    carriers are lower-case templates with one "{}" slot, for example
    "the answer is {}". Steps, in this order:
    1. lower-case, drop spaces at both ends, drop one trailing period;
    2. if the WHOLE string fits a carrier, keep only the slot. When several fit,
       use the one with the most fixed text;
    3. map the result through aliases (lower-case surface -> canonical); keep it
       unchanged when it is not listed.
    """
    raise NotImplementedError("HINT: A carrier has a part before the slot and a part after it. Test both ends, and prefer the most specific carrier.")


def cluster(samples: list[str], judge) -> list[list[int]]:
    """Group sample indices by meaning.

    Greedy: take samples in order; put each into the first cluster whose FIRST
    member the judge calls equivalent, else open a new cluster. Every index is
    in exactly one cluster.
    """
    raise NotImplementedError("HINT: Compare each new sample with one representative per cluster.")


def cluster_entropy(clusters: list[list[int]]) -> float:
    """H = -sum p ln p in nats, where p is the share of samples in each cluster.

    This is the frequency estimator of Lesson 7.4, not a published estimator.
    """
    raise NotImplementedError("HINT: One cluster must give exactly 0, and m singletons must give ln m.")


def audit_clusters(clusters: list[list[int]], gold: list[str]) -> dict:
    """Judge errors against audited meaning ids (gold[i] for sample i).

    Over all unordered pairs of samples return
    - "split": pairs with the same gold meaning placed in different clusters;
    - "merge": pairs with different gold meanings placed in one cluster.
    """
    raise NotImplementedError('HINT: Walk over pairs, not over clusters. Each pair has a gold answer and a judge answer to "same meaning?".')
