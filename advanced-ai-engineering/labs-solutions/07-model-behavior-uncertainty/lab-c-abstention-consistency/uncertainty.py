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
    s = text.lower().strip()
    s = s[:-1] if s.endswith(".") else s
    best = None
    for c in carriers:
        pre, post = c.split("{}")
        fits = s.startswith(pre) and s.endswith(post) and len(s) > len(pre) + len(post)
        if fits and (best is None or len(pre) + len(post) > best[0]):
            best = (len(pre) + len(post), s[len(pre):len(s) - len(post)])
    s = best[1].strip() if best else s
    return aliases.get(s, s)


def cluster(samples: list[str], judge) -> list[list[int]]:
    """Group sample indices by meaning.

    Greedy: take samples in order; put each into the first cluster whose FIRST
    member the judge calls equivalent, else open a new cluster. Every index is
    in exactly one cluster.
    """
    out: list[list[int]] = []
    for i, s in enumerate(samples):
        for c in out:
            if judge(samples[c[0]], s):
                c.append(i)
                break
        else:
            out.append([i])
    return out


def cluster_entropy(clusters: list[list[int]]) -> float:
    """H = -sum p ln p in nats, where p is the share of samples in each cluster.

    This is the frequency estimator of Lesson 7.4, not a published estimator.
    """
    m = sum(len(c) for c in clusters)
    return sum(-(len(c) / m) * math.log(len(c) / m) for c in clusters) + 0.0


def audit_clusters(clusters: list[list[int]], gold: list[str]) -> dict:
    """Judge errors against audited meaning ids (gold[i] for sample i).

    Over all unordered pairs of samples return
    - "split": pairs with the same gold meaning placed in different clusters;
    - "merge": pairs with different gold meanings placed in one cluster.
    """
    where = {i: k for k, c in enumerate(clusters) for i in c}
    split = merge = 0
    for i in range(len(gold)):
        for j in range(i):
            same_gold, same_cluster = gold[i] == gold[j], where[i] == where[j]
            split += same_gold and not same_cluster
            merge += same_cluster and not same_gold
    return {"split": split, "merge": merge}
