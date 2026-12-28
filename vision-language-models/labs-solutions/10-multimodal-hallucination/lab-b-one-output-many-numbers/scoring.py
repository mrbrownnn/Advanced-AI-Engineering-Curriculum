"""Reference implementation of LAB B."""
from __future__ import annotations

import math
import re
from collections import defaultdict


def official(text: str, label: str | None = None) -> str:
    words = text.split(".")[0].replace(",", "").split(" ")
    return "no" if {"No", "not", "no"} & set(words) else "yes"


def vcd(text: str, label: str) -> str:
    if label in text.lower():
        return label
    return "no" if label == "yes" else "yes"


_LMMS = (re.compile(r"\\boxed\{\s*(yes|no)\s*\}|<answer>\s*(yes|no)\s*</answer>", re.I),
         re.compile(r"\banswer(?: is|:)\s+(yes|no)\b", re.I),
         re.compile(r"^\s*(yes|no)[.!]?\s*$", re.I | re.M),
         re.compile(r"^\s*(yes|no)[,.]", re.I))


def lmms(text: str, label: str | None = None) -> str | None:
    for pattern in _LMMS:
        m = pattern.search(text)
        if m:
            return next(g for g in m.groups() if g).lower()
    return None


def repope(text: str, label: str | None = None) -> str | None:
    text = text.lower()
    return "yes" if "yes" in text else "no" if "no" in text else None      # "not" contains "no"


def counts(preds, labels) -> dict[str, int]:
    c = dict.fromkeys(("tp", "fp", "tn", "fn", "unread_pos", "unread_neg"), 0)
    for p, y in zip(preds, labels, strict=True):
        if p is None:
            c["unread_pos" if y == "yes" else "unread_neg"] += 1
        else:
            c[("t" if p == y else "f") + ("p" if p == "yes" else "n")] += 1
    return c


def _ratio(a, b):
    return a / b if b else 0.0


def metrics(c: dict[str, int], harness: str = "b328f2b") -> dict[str, float]:
    if harness not in ("b328f2b", "f95f681", "pre-1592", "drop"):
        raise ValueError(harness)
    tp, fp, tn, fn, up, un = (c[k] for k in ("tp", "fp", "tn", "fn", "unread_pos", "unread_neg"))
    if harness == "drop":
        up = un = 0
    n = tp + fp + tn + fn + up + un
    p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn + (up if harness == "b328f2b" else 0))
    yes = tp + fn + up if harness == "pre-1592" else tp + fp
    return {"acc": _ratio(tp + tn, n), "p": p, "r": r, "f1": _ratio(2 * p * r, p + r), "yes": _ratio(yes, n)}


def design_se(acc: float, n: int, per_image: int = 1, rho: float = 0.0) -> float:
    return math.sqrt(acc * (1 - acc) / n * (1 + (per_image - 1) * rho))


def clustered_se(correct, image_ids) -> float:
    correct = [float(x) for x in correct]
    n, mean = len(correct), sum(correct) / len(correct)
    sums = defaultdict(float)
    for x, g in zip(correct, image_ids, strict=True):
        sums[g] += x - mean
    k = len(sums)
    return math.sqrt(k / (k - 1) * sum(e * e for e in sums.values())) / n


def spread(values) -> float:
    values = list(values)
    return max(values) - min(values)
