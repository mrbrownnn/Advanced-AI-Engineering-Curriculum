"""Layered gate, quarantine and overrides (Lesson 8.2).

A batch is a dict: batch_id, orders, profiles, control_total_cents.
- orders:   order_id int, user_id str, amount_cents int, event_ts int (epoch s), note str
- profiles: user_id str, country str, consent bool, retain_until int (epoch s)
- control_total_cents: total order amount as declared by the source system
check_* functions return a list of Anomaly and never change the batch. An empty
list means "this layer found nothing", not "the batch is correct".
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Anomaly:
    layer: str
    reason: str
    observed: object
    threshold: object


@dataclass(frozen=True)
class Override:
    batch_id: str
    reason: str
    owner: str
    justification: str
    expires_at: int
    revalidated: bool


@dataclass
class Decision:
    status: str
    blocking: list = field(default_factory=list)
    overridden: list = field(default_factory=list)


SCHEMA = {
    "orders": {"order_id": int, "user_id": str, "amount_cents": int, "event_ts": int, "note": str},
    "profiles": {"user_id": str, "country": str, "consent": bool, "retain_until": int},
}


def check_schema(batch, countries) -> list[Anomaly]:
    out = []
    for table, cols in SCHEMA.items():
        for col, typ in cols.items():
            bad = sum(1 for r in batch[table] if type(r.get(col)) is not typ)
            if bad:
                out.append(Anomaly("schema", f"type_or_null:{table}.{col}", bad, 0))
    bad = sum(1 for o in batch["orders"]
              if type(o.get("amount_cents")) is int and not 0 <= o["amount_cents"] <= 10**6)
    if bad:
        out.append(Anomaly("schema", "range:orders.amount_cents", bad, 0))
    bad = sum(1 for o in batch["orders"] if type(o.get("event_ts")) is int and o["event_ts"] < 0)
    if bad:
        out.append(Anomaly("schema", "range:orders.event_ts", bad, 0))
    bad = sum(1 for p in batch["profiles"] if p.get("country") not in countries)
    if bad:
        out.append(Anomaly("schema", "enum:profiles.country", bad, 0))
    return out


def left_join(orders, profiles) -> list[dict]:
    """orders LEFT JOIN profiles USING (user_id): copies of the order rows plus "country".

    One output row per matching profile row; one row with country None if there is
    no match. Keep order rows in order.
    """
    raise NotImplementedError("HINT: how many output rows does an order with m matching profiles produce?")


def check_relational(batch) -> list[Anomaly]:
    """Relational checks, layer "relational". Use exactly these reasons, in this order:

    - "dimension_key_not_unique": observed = number of user_id values with more than
      one profile row, threshold 0
    - "row_conservation": observed = joined rows, threshold = order rows
    - "orphan_key": observed = orders whose user_id has no profile, threshold 0
    - "control_total": observed = joined sum of amount_cents, threshold = declared total
    """
    raise NotImplementedError("HINT: Lesson 8.2 lists three invariants that catch the join; the last one needs a number from outside the pipeline")


def check_semantic(batch, window) -> list[Anomaly]:
    """Meaning checks, layer "semantic". observed = number of bad orders, threshold 0:

    - "event_ts_outside_window": event_ts not in [window[0], window[1])
    - "text_encoding": note holds U+FFFD, or is UTF-8 text that was decoded as
      Latin-1 (for example "hÃ\xa0ng" for "hàng"). Correct accented text must pass.
    """
    raise NotImplementedError("HINT: a plausible time range separates seconds from milliseconds; for encoding, try to undo the suspected mistake")


def check_policy(batch, now: int) -> list[Anomaly]:
    """Layer "policy", reason "ineligible_subject", threshold 0.

    observed = profile rows used by at least one order that have no consent or with
    retain_until <= now. Rows that no order uses are not counted.
    """
    raise NotImplementedError("HINT: eligibility is metadata; the bytes of the data say nothing about it")


def consumer_canary(batch, reference_share: dict[str, float], tolerance: float) -> list[Anomaly]:
    """Layer "canary", reason "revenue_share_moved".

    Compute each country's share of joined revenue. observed = the largest absolute
    difference from reference_share, rounded to 4 decimals; threshold = tolerance.
    Report an anomaly only if the unrounded difference is > tolerance.
    """
    raise NotImplementedError("HINT: act like the consumer: use the joined table, then compare with the last accepted release")


def decide(batch_id: str, anomalies, overrides=(), now: int = 0) -> Decision:
    """"release" if no anomaly blocks, else "quarantine".

    An override covers an anomaly only if batch id and reason both match, owner and
    justification are not blank, now < expires_at, and revalidated is True. Layer
    "policy" can never be overridden. blocking and overridden keep input order, so
    an overridden anomaly stays on record.
    """
    raise NotImplementedError("HINT: an override accepts one named risk in one batch for a limited time")


def run_gate(batch, *, window, now, countries, reference_share=None, tolerance=0.10, overrides=()) -> Decision:
    """Provided. Schema first: later layers read typed fields, so they wait for a schema pass."""
    found = check_schema(batch, countries)
    if not found:
        found = check_relational(batch) + check_semantic(batch, window) + check_policy(batch, now)
        if reference_share:
            found += consumer_canary(batch, reference_share, tolerance)
    return decide(batch["batch_id"], found, overrides, now)
