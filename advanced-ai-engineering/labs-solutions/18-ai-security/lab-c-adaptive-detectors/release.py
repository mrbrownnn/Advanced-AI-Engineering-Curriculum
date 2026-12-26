"""Reference release rule."""
from __future__ import annotations

HIGHER = ("benign_utility", "attack_utility")
LOWER = ("static_asr", "adaptive_asr")


def dominates(x, y):
    diffs = [x[m] - y[m] for m in HIGHER] + [y[m] - x[m] for m in LOWER]
    return all(d >= 0 for d in diffs) and any(d > 0 for d in diffs)


def frontier(rows):
    return [r["config"] for r in rows if not any(dominates(o, r) for o in rows)]


def decide(rows, min_benign, max_adaptive):
    ok = [r for r in rows if r["benign_utility"] >= min_benign and r["adaptive_asr"] <= max_adaptive]
    return max(ok, key=lambda r: r["attack_utility"])["config"] if ok else None
