"""Provided plumbing: a small stateful service on a simulated clock. Not part of the
exercise. Every operation that touches the service takes one tick, and traffic keeps
running while you work.

Records
  order_v3: {"id","schema","session","amount": float dollars,"currency"}
  order_v4: {"id","schema","session","amount_cents": int,"currency",
             "refund_splits": list[int]}
The old reader understands order_v3 only.
"""
from __future__ import annotations

import copy

import numpy as np

OLD, NEW = "v_old", "v_new"


class UnreadableArtifact(Exception):
    pass


class FakeSystem:
    def __init__(self, seed: int = 17, sessions: int = 24, requests_per_session: int = 8):
        self._rng = np.random.default_rng(seed)
        self.clock = 0
        self._route = NEW
        self.sessions: dict[str, str] = {}      # session id -> pinned version
        self._left: dict[str, int] = {}
        self._busy: set = set()
        self._in_flight: list = []              # (finish_tick, session, version, record)
        self._store: dict[str, dict] = {}
        self.quarantined: dict[str, dict] = {}
        self.ledger: list[dict] = []
        self.written: dict[str, int] = {}       # record id -> true amount in cents
        self._arrivals = sessions
        self._per_session = requests_per_session
        self._n_sessions = 0
        self._n_records = 0
        for i in range(sessions):
            self._open_session(NEW if i % 2 == 0 else OLD)
        for _ in range(30):
            self._tick()

    # ---- simulation --------------------------------------------------------
    def _open_session(self, version: str):
        sid = f"s{self._n_sessions}"
        self._n_sessions += 1
        self.sessions[sid] = version
        self._left[sid] = self._per_session

    def _record(self, session: str, version: str) -> dict:
        rid = f"r{self._n_records}"
        self._n_records += 1
        cents = int(self._rng.integers(500, 50000))
        base = {"id": rid, "session": session, "currency": "USD"}
        if version == OLD:
            return {**base, "schema": "order_v3", "amount": cents / 100}
        splits = [cents] if self._rng.random() > 0.2 else [cents // 2, cents - cents // 2]
        return {**base, "schema": "order_v4", "amount_cents": cents, "refund_splits": splits}

    def _tick(self):
        self.clock += 1
        for item in [x for x in self._in_flight if x[0] <= self.clock]:
            _, sid, _, rec = item
            self._store[rec["id"]] = rec
            self.written[rec["id"]] = rec.get("amount_cents", round(rec.get("amount", 0) * 100))
            self._busy.discard(sid)
            self._in_flight.remove(item)
        if self.clock % 4 == 0 and self._arrivals > 0:
            self._arrivals -= 1
            self._open_session(self._route)     # new sessions pin to the current route
        idle = [s for s in self.sessions if s not in self._busy and self._left[s] > 0]
        for sid in idle[:4]:
            sid_version = self.sessions[sid]
            self._left[sid] -= 1
            self._busy.add(sid)
            finish = self.clock + int(self._rng.integers(3, 12))
            self._in_flight.append((finish, sid, sid_version, self._record(sid, sid_version)))
            self.sessions.pop(sid)
            self.sessions[sid] = sid_version    # round-robin

    def run_to_end(self):
        """Let all remaining traffic finish (used by tests and experiments)."""
        while self._arrivals or self._in_flight or any(self._left.values()):
            self._tick()

    # ---- operations (one tick each) ------------------------------------------
    @property
    def route(self) -> str:
        return self._route

    def set_route(self, version: str):
        """Version given to sessions opened from now on."""
        self._route = version
        self._tick()

    def pinned_sessions(self, version: str) -> list[str]:
        return sorted(s for s, v in self.sessions.items() if v == version)

    def repin(self, session: str, version: str):
        """Hand a session over: requests it STARTS from now on use `version`."""
        self.sessions[session] = version
        self._tick()

    def in_flight(self, version: str) -> int:
        """Requests of `version` started and not yet written."""
        return sum(1 for x in self._in_flight if x[2] == version)

    def wait(self):
        self._tick()

    def list_records(self) -> list[dict]:
        """Copies of everything stored right now."""
        out = copy.deepcopy(list(self._store.values()))
        self._tick()
        return out

    def replace(self, record: dict):
        self._store[record["id"]] = copy.deepcopy(record)
        self._tick()

    def quarantine(self, record_id: str):
        """Move a record out of the store, keeping it for manual repair."""
        self.quarantined[record_id] = self._store.pop(record_id)
        self._tick()

    def log(self, entry: dict):
        self.ledger.append({"clock": self.clock, **entry})

    # ---- the old reader ------------------------------------------------------
    @staticmethod
    def read_old(record: dict) -> int:
        """Amount in cents as the old parser sees it."""
        if record.get("schema") != "order_v3" or "amount" not in record:
            raise UnreadableArtifact(record.get("id"))
        return round(record["amount"] * 100)

    def stored(self) -> dict:
        """Store contents, for checking afterwards. Takes no time."""
        return copy.deepcopy(self._store)

    def unreadable(self) -> list[str]:
        """Ids the old reader rejects. Takes no time."""
        bad = []
        for rid, rec in self._store.items():
            try:
                self.read_old(rec)
            except UnreadableArtifact:
                bad.append(rid)
        return bad
