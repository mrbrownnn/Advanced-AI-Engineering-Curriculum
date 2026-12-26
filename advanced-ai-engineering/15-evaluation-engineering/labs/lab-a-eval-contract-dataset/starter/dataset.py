"""Immutable dataset manifest: which items count, which do not, and why."""
from __future__ import annotations


def normalize_text(text: str) -> str:
    """Lower-case, replace every non-alphanumeric run with one space, strip."""
    raise NotImplementedError("HINT: two prompts that differ only in case or punctuation must become equal.")


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of the sets of word 3-grams of the two normalized texts.
    Texts shorter than three words are compared as one gram. Range 0..1."""
    raise NotImplementedError("HINT: shared word 3-grams over all word 3-grams.")


def is_leaked(item) -> bool:
    """True when the expected answer appears as words inside the prompt."""
    raise NotImplementedError("HINT: can the answer be read off the prompt?")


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
    raise NotImplementedError("HINT: one pass in a fixed order; every item leaves with one reason or is included.")
