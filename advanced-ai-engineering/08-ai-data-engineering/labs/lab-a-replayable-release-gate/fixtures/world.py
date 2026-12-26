"""Provided plumbing for Lab A. Nothing to fill in here.

All data is synthetic. It holds the Lesson 8.1 ledger, a mutable upstream source,
a paraphraser that behaves like a hosted API (never the same answer twice), and
a generator of order/profile batches with one planted defect each.
"""
from __future__ import annotations

import copy
import random

# ---- Lesson 8.1 ledger -------------------------------------------------------
S1 = [
    {"id": "s1/r1", "version": 1, "text": "Reset the router by holding the button for 10 s."},
    {"id": "s1/r2", "version": 1, "text": "Warranty lasts 12 months."},
    {"id": "s1/r3", "version": 1, "text": "Call Jane Doe at 555-0100 to book a repair."},
]
S2 = [{"id": "s2/r4", "version": 1, "text": "reset the router by holding the button for 10 s."}]
S1_CORRECTED = [S1[0], {"id": "s1/r2", "version": 2, "text": "Warranty lasts 24 months."}, S1[2]]


class MutableSource:
    """An upstream URI. The owner can overwrite the rows at any time."""

    def __init__(self, uri: str, rows: list[dict]):
        self.uri, self._rows = uri, copy.deepcopy(rows)

    def read(self) -> list[dict]:
        return copy.deepcopy(self._rows)

    def overwrite(self, rows: list[dict]) -> None:
        self._rows = copy.deepcopy(rows)


class HostedParaphraser:
    """Pretends to be a remote generator: same input, different output on each call."""

    revision = "para-2026-01"

    def __init__(self):
        self.calls = 0

    def __call__(self, text: str) -> str:
        self.calls += 1
        return f"In other words (draft {self.calls}): {text}"


def synth_rows(generator, parents: list[tuple[str, str]], start: int = 1) -> list[dict]:
    """One synthetic row per (parent id, parent text); ids syn<start>, syn<start+1>, ..."""
    return [{"id": f"syn{i}", "version": 1, "text": generator(text), "parents": [pid],
             "generator": generator.revision}
            for i, (pid, text) in enumerate(parents, start)]


# ---- Lesson 8.2 batches ------------------------------------------------------
DAY = 86_400
T0 = 1_727_700_000                      # 2024-09-30 UTC, epoch seconds
WINDOW = (T0 - 30 * DAY, T0 + DAY)      # collection window of every batch
NOW = T0 + 2 * DAY                      # "today" for every policy decision
COUNTRIES = ("VN", "SG", "DE", "BR")
REVENUE_SHARE = {"VN": 0.40, "SG": 0.30, "DE": 0.20, "BR": 0.10}   # last accepted release


def lesson_batch() -> dict:
    """The Lesson 8.2 worked example: u1 has two profile rows."""
    orders = [(101, "u1", 1250), (102, "u2", 4000), (103, "u1", 999), (104, "u3", 1500)]
    profiles = [("u1", "VN"), ("u1", "SG"), ("u2", "DE"), ("u3", "BR")]
    return _batch("lesson-8.2",
                  [_order(o, u, a, T0) for o, u, a in orders],
                  [_profile(u, c) for u, c in profiles])


def _order(oid, user, cents, ts):
    return {"order_id": oid, "user_id": user, "amount_cents": cents, "event_ts": ts,
            "note": "Giao hàng nhanh"}


def _profile(user, country):
    return {"user_id": user, "country": country, "consent": True, "retain_until": T0 + 365 * DAY}


def _batch(batch_id, orders, profiles):
    return {"batch_id": batch_id, "orders": orders, "profiles": profiles,
            # Declared by the source system, not computed by our pipeline:
            "control_total_cents": sum(o["amount_cents"] for o in orders)}


def clean_batch(seed: int, n_users: int = 60, n_orders: int = 200) -> dict:
    """A valid batch. Order sizes are skewed, so country shares move by chance."""
    rng = random.Random(seed)
    users = [f"u{i:03d}" for i in range(n_users)]
    profiles = [_profile(u, rng.choices(COUNTRIES, [REVENUE_SHARE[c] for c in COUNTRIES])[0])
                for u in users]
    orders = [_order(1000 + i, rng.choice(users), int(100 * rng.lognormvariate(3.0, 0.8)) + 1,
                     rng.randrange(*WINDOW)) for i in range(n_orders)]
    return _batch(f"clean-{seed}", orders, profiles)


def _unit(b, rng):          # one producer starts to emit milliseconds
    for o in rng.sample(b["orders"], 20):
        o["event_ts"] *= 1000


def _encoding(b, rng):      # UTF-8 bytes decoded as Latin-1
    for o in rng.sample(b["orders"], 20):
        o["note"] = o["note"].encode("utf-8").decode("latin-1")


def _join(b, rng):          # upstream emits one row per profile version
    for p in rng.sample(b["profiles"], 6):
        b["profiles"].append({**p, "country": rng.choice(COUNTRIES)})


def _missing_id(b, rng):
    for o in rng.sample(b["orders"], 3):
        o["user_id"] = None


def _orphan(b, rng):        # orders point at a user the profile table does not have
    gone = rng.choice(b["orders"])["user_id"]
    b["profiles"] = [p for p in b["profiles"] if p["user_id"] != gone]


def _eligibility(b, rng):   # consent withdrawn; the bytes of the orders do not change
    buyers = {o["user_id"] for o in b["orders"]}
    rng.choice([p for p in b["profiles"] if p["user_id"] in buyers])["consent"] = False


def _dollars(b, rng):       # one producer writes whole dollars into amount_cents
    for o in rng.sample(b["orders"], 40):
        o["amount_cents"] = max(1, o["amount_cents"] // 100)


def _country_swap(b, rng):  # two enum codes exchanged upstream
    swap = {"VN": "BR", "BR": "VN"}
    for p in b["profiles"]:
        p["country"] = swap.get(p["country"], p["country"])


DEFECTS = {"unit_ms": _unit, "encoding": _encoding, "join_fanout": _join, "missing_id": _missing_id,
           "orphan_key": _orphan, "eligibility": _eligibility, "dollars_as_cents": _dollars,
           "country_swap": _country_swap}


def defective_batch(kind: str, seed: int) -> dict:
    """clean_batch(seed) with exactly one planted defect. The control total stays as declared."""
    b = copy.deepcopy(clean_batch(seed))
    DEFECTS[kind](b, random.Random(10_000 + seed))
    b["batch_id"] = f"{kind}-{seed}"
    return b
