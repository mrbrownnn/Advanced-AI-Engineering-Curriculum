"""Reference: declared mixtures and synthetic ancestry (Lesson 8.5)."""
from __future__ import annotations

import numpy as np

REQUIRED = ("parents", "generator", "prompt", "seed", "round", "judge", "decision")


def synthetic_share(records, unit: str) -> float:
    if unit not in ("examples", "tokens"):
        raise ValueError("declare the unit: 'examples' or 'tokens'")
    w = [1 if unit == "examples" else r["tokens"] for r in records]
    return sum(a for a, r in zip(w, records) if r["origin"] == "synthetic") / sum(w)


def _take(records, budget, rng):
    out, used = [], 0
    if not records or budget <= 0:
        return out
    while True:
        for i in rng.permutation(len(records)):
            if used + records[i]["tokens"] > budget:
                return out
            out.append(records[i])
            used += records[i]["tokens"]


def compose(real, synthetic, budget_tokens: float, share: float, seed: int) -> list[dict]:
    if not 0 <= share <= 1:
        raise ValueError("share must be in [0, 1]")
    if (share > 0 and not synthetic) or (share < 1 and not real):
        raise ValueError("a requested part of the mixture is empty")
    rng = np.random.default_rng(seed)
    return _take(real, (1 - share) * budget_tokens, rng) + _take(synthetic, share * budget_tokens, rng)


def ancestry_errors(records) -> dict[str, list[str]]:
    by_id = {r["id"]: r for r in records}
    grounded = {i for i, r in by_id.items() if r["origin"] == "real"}
    changed = True
    while changed:
        new = {i for i, r in by_id.items() if i not in grounded and r.get("parents")
               and all(p in grounded for p in r["parents"])}
        changed = bool(new)
        grounded |= new
    out = {}
    for r in records:
        if r["origin"] == "real":
            continue
        bad = [f for f in REQUIRED if r.get(f) is None or r.get(f) == [] or r.get(f) == ""]
        if r.get("parents") and r["id"] not in grounded:
            bad.append("ungrounded")
        if bad:
            out[r["id"]] = bad
    return out


def novelty(synthetic_x, real_x, radius: float) -> dict[str, float]:
    s, r = np.asarray(synthetic_x, float), np.asarray(real_x, float)
    near = np.sqrt(((s[:, None] - r[None]) ** 2).sum(2)).min(1)
    cover = np.sqrt(((r[:, None] - s[None]) ** 2).sum(2)).min(1)
    return {"novel": float((near > radius).mean()), "real_covered": float((cover <= radius).mean())}
