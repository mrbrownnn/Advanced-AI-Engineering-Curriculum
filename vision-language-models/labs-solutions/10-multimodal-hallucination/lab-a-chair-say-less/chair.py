"""Reference implementation of LAB A."""
from __future__ import annotations

import re
from collections import Counter

IRREGULAR = {"bus": "bus", "buses": "bus", "benches": "bench", "glass": "glass"}


def singular(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def read_synonyms(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        forms = [f.strip() for f in line.split(",") if f.strip()]
        out.update({f: forms[0] for f in forms})
    return out


def caption_mentions(caption: str, synonyms: dict[str, str]) -> list[tuple[str, str]]:
    words = [singular(w) for w in re.findall(r"[a-z]+|[^a-z\s]", caption.lower())]
    out, i = [], 0
    while i < len(words):
        pair = " ".join(words[i:i + 2])
        name = pair if pair in synonyms else words[i]
        if name in synonyms:
            out.append((synonyms[name], name))
        i += 2 if name == pair and " " in pair else 1
    return out


def ground_truth(annotation: dict, synonyms: dict[str, str], sources=("segments", "captions")) -> set[str]:
    truth = set()
    if "segments" in sources:
        truth |= set(annotation["segments"])
    if "captions" in sources:
        truth |= {c for ref in annotation["references"] for c, _ in caption_mentions(ref, synonyms)}
    return truth


def chair(mentions, truths, unique: bool = False) -> dict:
    if not mentions or len(mentions) != len(truths):
        raise ValueError("need one ground-truth set per caption and at least one caption")
    cats = [[c for c, _ in m] for m in mentions]
    if unique:
        cats = [sorted(set(c)) for c in cats]
    m = [len(c) for c in cats]
    h = [sum(x not in t for x in c) for c, t in zip(cats, truths)]
    return {"chair_i": sum(h) / sum(m) if sum(m) else None, "chair_s": sum(x > 0 for x in h) / len(h),
            "mentions": sum(m) / len(m), "n_mentions": sum(m), "n_hallucinated": sum(h), "n_captions": len(h)}


def flag_audit(mentions, truths) -> list[tuple[str, int, int]]:
    total, flagged = Counter(), Counter()
    for ms, t in zip(mentions, truths):
        for c, words in ms:
            total[words] += 1
            flagged[words] += c not in t
    return sorted(((w, f, total[w]) for w, f in flagged.items() if f), key=lambda r: (-r[1], r[0]))


def match_mentions(a, b) -> tuple[list, list]:
    keep = [min(len(x), len(y)) for x, y in zip(a, b)]
    return [x[:k] for x, k in zip(a, keep)], [y[:k] for y, k in zip(b, keep)]
