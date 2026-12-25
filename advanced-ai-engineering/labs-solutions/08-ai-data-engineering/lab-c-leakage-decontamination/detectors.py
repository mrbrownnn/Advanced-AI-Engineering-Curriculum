"""Reference: five matchers and their audit (Lesson 8.4)."""
from __future__ import annotations

import re

from scipy.stats import beta

from world import hash64


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def exact_match(a: str, b: str) -> float:
    return float(a == b)


def normalized_match(a: str, b: str) -> float:
    return float(normalize(a) == normalize(b))


def shingles(text: str, k: int = 3) -> frozenset:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(tuple(words[i:i + k]) for i in range(len(words) - k + 1))


def jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def minhash_signature(items, num_hashes: int) -> tuple:
    if not items:
        raise ValueError("empty set has no signature")
    return tuple(min(hash64(seed, x) for x in items) for seed in range(num_hashes))


def minhash_similarity(sig_a, sig_b) -> float:
    if len(sig_a) != len(sig_b):
        raise ValueError("signatures use different hash families")
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def concepts_of(text: str, lexicon: dict[str, int]) -> frozenset:
    return frozenset(lexicon[w] for w in re.findall(r"\w+", text.lower()) if w in lexicon)


def concept_similarity(a, b) -> float:
    return len(a & b) / (len(a) * len(b)) ** 0.5 if a and b else 0.0


def audit(flags, labels) -> dict:
    tp = sum(1 for f, y in zip(flags, labels, strict=True) if f and y)
    fp = sum(1 for f, y in zip(flags, labels, strict=True) if f and not y)
    fn = sum(1 for f, y in zip(flags, labels, strict=True) if not f and y)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def residual_upper_bound(found: int, audited: int, confidence: float = 0.95) -> float:
    if not 0 <= found <= audited or audited < 1:
        raise ValueError("need 0 <= found <= audited and audited >= 1")
    return 1.0 if found == audited else float(beta.ppf(confidence, found + 1, audited - found))
