"""Reference: layered gate, quarantine and overrides (Lesson 8.2)."""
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
    index: dict = {}
    for p in profiles:
        index.setdefault(p["user_id"], []).append(p)
    out = []
    for o in orders:
        for p in index.get(o["user_id"]) or [{"country": None}]:
            out.append({**o, "country": p["country"]})
    return out


def check_relational(batch) -> list[Anomaly]:
    orders, profiles = batch["orders"], batch["profiles"]
    out = []
    dup = sum(1 for c in Counter(p["user_id"] for p in profiles).values() if c > 1)
    if dup:
        out.append(Anomaly("relational", "dimension_key_not_unique", dup, 0))
    joined = left_join(orders, profiles)
    if len(joined) != len(orders):
        out.append(Anomaly("relational", "row_conservation", len(joined), len(orders)))
    known = {p["user_id"] for p in profiles}
    orphans = sum(1 for o in orders if o["user_id"] not in known)
    if orphans:
        out.append(Anomaly("relational", "orphan_key", orphans, 0))
    total = sum(r["amount_cents"] for r in joined)
    if total != batch["control_total_cents"]:
        out.append(Anomaly("relational", "control_total", total, batch["control_total_cents"]))
    return out


def check_semantic(batch, window) -> list[Anomaly]:
    lo, hi = window
    out = []
    bad = sum(1 for o in batch["orders"] if not lo <= o["event_ts"] < hi)
    if bad:
        out.append(Anomaly("semantic", "event_ts_outside_window", bad, 0))

    def mojibake(s):
        if "\ufffd" in s:
            return True
        try:
            return s.encode("latin-1").decode("utf-8") != s
        except UnicodeError:
            return False
    bad = sum(1 for o in batch["orders"] if mojibake(o["note"]))
    if bad:
        out.append(Anomaly("semantic", "text_encoding", bad, 0))
    return out


def check_policy(batch, now: int) -> list[Anomaly]:
    used = {o["user_id"] for o in batch["orders"]}
    bad = sum(1 for p in batch["profiles"]
              if p["user_id"] in used and (not p["consent"] or p["retain_until"] <= now))
    return [Anomaly("policy", "ineligible_subject", bad, 0)] if bad else []


def consumer_canary(batch, reference_share: dict[str, float], tolerance: float) -> list[Anomaly]:
    joined = left_join(batch["orders"], batch["profiles"])
    total = sum(r["amount_cents"] for r in joined)
    by = Counter()
    for r in joined:
        by[r["country"]] += r["amount_cents"]
    worst = max(abs(by[c] / total - s) for c, s in reference_share.items())
    return [Anomaly("canary", "revenue_share_moved", round(worst, 4), tolerance)] if worst > tolerance else []


def decide(batch_id: str, anomalies, overrides=(), now: int = 0) -> Decision:
    def covered(a):
        return a.layer != "policy" and any(
            o.batch_id == batch_id and o.reason == a.reason and o.owner.strip() and o.justification.strip()
            and now < o.expires_at and o.revalidated for o in overrides)
    over = [a for a in anomalies if covered(a)]
    block = [a for a in anomalies if not covered(a)]
    return Decision("quarantine" if block else "release", block, over)


def run_gate(batch, *, window, now, countries, reference_share=None, tolerance=0.10, overrides=()) -> Decision:
    """Provided. Schema first: later layers read typed fields, so they wait for a schema pass."""
    found = check_schema(batch, countries)
    if not found:
        found = check_relational(batch) + check_semantic(batch, window) + check_policy(batch, now)
        if reference_share:
            found += consumer_canary(batch, reference_share, tolerance)
    return decide(batch["batch_id"], found, overrides, now)
