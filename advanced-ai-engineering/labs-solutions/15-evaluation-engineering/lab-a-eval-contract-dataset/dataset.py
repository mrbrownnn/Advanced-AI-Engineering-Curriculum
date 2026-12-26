"""Immutable dataset manifest: which items count, which do not, and why."""
from __future__ import annotations

import hashlib
import json
import re

from contract import contract_hash


def normalize_text(text: str) -> str:
    """Lower-case, replace every non-alphanumeric run with one space, strip."""
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the sets of word 3-grams of the two normalized texts.
    Texts shorter than three words are compared as one gram. Range 0..1."""
    def grams(t):
        w = normalize_text(t).split()
        return {tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))}
    x, y = grams(a), grams(b)
    return len(x & y) / len(x | y)


def is_leaked(item) -> bool:
    """True when the expected answer appears as words inside the prompt."""
    answer = normalize_text(item.answer)
    return bool(answer) and f" {answer} " in f" {normalize_text(item.text)} "


def build_manifest(items, contract: dict, as_of_day: int, results_day: int,
                   exclusion_requests=()) -> dict:
    """Decide membership once, reproducibly. The result must not depend on the order
    of `items`, and must not read any system outcome.

    Rules, in this order. Each excluded item gets exactly one reason string:
      "stale"                    captured_day < as_of_day - max_age_days
      "leakage"                  is_leaked(item)
      "duplicate"                similarity >= near_dup_threshold to an item already kept
      "leakage"                  same, but the kept item is in "dev" and this one in
                                 "holdout" (the protected split is contaminated)
      "pre_registered_exclusion" requested with requested_day <= results_day
      "user_cap"                 beyond max_rows_per_user for its user_id
    For duplicates and the user cap, visit items from earliest captured_day, ties by
    item_id; the first one visited is kept. A dev item and its holdout copy keep the
    dev item whatever their dates.
    A request with requested_day > results_day excludes nothing; its item_id is listed
    in "rejected_exclusions".

    Returns {"contract_hash", "included": sorted ids, "excluded": {id: reason},
             "lineage": {kept_id: sorted dropped duplicate ids},
             "rejected_exclusions": sorted ids,
             "hash": SHA-256 over the four fields above plus contract_hash}.
    """
    excluded, lineage = {}, {}
    cutoff = as_of_day - contract["max_age_days"]
    early = {r["item_id"] for r in exclusion_requests if r["requested_day"] <= results_day}
    late = sorted({r["item_id"] for r in exclusion_requests if r["requested_day"] > results_day})
    order = sorted(items, key=lambda i: (i.split != "dev", i.captured_day, i.item_id))
    kept, index, per_user = [], {}, {}
    threshold = contract["near_dup_threshold"]
    for it in order:
        if it.captured_day < cutoff:
            excluded[it.item_id] = "stale"
            continue
        if is_leaked(it):
            excluded[it.item_id] = "leakage"
            continue
        words = normalize_text(it.text).split()
        keys = {tuple(words[i:i + 3]) for i in range(max(1, len(words) - 2))}
        candidates = sorted({j for k in keys for j in index.get(k, ())})
        match = next((kept[j] for j in candidates
                      if similarity(it.text, kept[j].text) >= threshold), None)
        if match is not None:
            excluded[it.item_id] = ("leakage" if match.split == "dev" and it.split == "holdout"
                                    else "duplicate")
            lineage.setdefault(match.item_id, []).append(it.item_id)
            continue
        for k in keys:
            index.setdefault(k, []).append(len(kept))
        kept.append(it)
    included = []
    for it in sorted(kept, key=lambda i: (i.captured_day, i.item_id)):
        if it.item_id in early:
            excluded[it.item_id] = "pre_registered_exclusion"
        elif per_user.get(it.user_id, 0) >= contract["max_rows_per_user"]:
            excluded[it.item_id] = "user_cap"
        else:
            per_user[it.user_id] = per_user.get(it.user_id, 0) + 1
            included.append(it.item_id)
    body = {
        "contract_hash": contract_hash(contract),
        "included": sorted(included),
        "excluded": dict(sorted(excluded.items())),
        "lineage": {k: sorted(v) for k, v in sorted(lineage.items())},
        "rejected_exclusions": late,
    }
    body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body
