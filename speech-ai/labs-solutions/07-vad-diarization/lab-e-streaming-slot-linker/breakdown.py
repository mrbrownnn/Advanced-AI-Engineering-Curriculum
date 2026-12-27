"""Reference: DER split at the slot cap (LAB E)."""
from __future__ import annotations

PARTS = ("miss", "fa", "confusion")


def pooled(sessions):
    total = sum(s["total"] for s in sessions)
    out = {k: sum(s[k] for s in sessions) / total for k in PARTS}
    return {**out, "der": sum(out.values())}


def split_at_cap(sessions, slots):
    return (pooled([s for s in sessions if s["speakers"] <= slots]), pooled([s for s in sessions if s["speakers"] > slots]))


def increase_shares(below, above):
    rise = above["der"] - below["der"]
    if rise <= 0:
        raise ValueError("DER did not increase")
    return {k: (above[k] - below[k]) / rise for k in PARTS}


def error_floor(ref_counts, slots):
    return 1 - sum(sorted(ref_counts, reverse=True)[:slots]) / sum(ref_counts)
