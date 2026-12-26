"""Two receivers for a relative effect (debit an account). Lesson 14.2.

Tables in the TxStore:
  account[name]     {"balance": int}
  idem[scope|key]   {"hash", "receipt", "at"}   purged after `retention_s`
  ledger[scope|key] {"hash", "receipt"}         never purged
  meta["epoch"]     highest ownership epoch accepted so far

`deliver` is a generator so that tests can interleave deliveries: put one bare
`yield` before EVERY store access (a whole transaction counts as one access) and
`return` the Response at the end. Receipts are "r-1", "r-2", ... in apply order.
"""
from __future__ import annotations

from dataclasses import dataclass

from sim import SimClock, TxStore


@dataclass(frozen=True)
class Request:
    scope: str
    key: str
    account: str
    amount: int
    epoch: int = 0

    @property
    def intent(self) -> dict:
        return {"account": self.account, "amount": self.amount}

    @property
    def record_id(self) -> str:
        return f"{self.scope}|{self.key}"


@dataclass(frozen=True)
class Response:
    status: str                 # APPLIED, REPLAYED, KEY_CONFLICT, STALE_EPOCH
    receipt: str | None = None  # set for APPLIED and REPLAYED


def intent_hash(intent: dict) -> str:
    """Stable digest of a canonical intent: key order must not matter."""
    raise NotImplementedError("HINT: serialise canonically before hashing")


class Receiver:
    """Shared plumbing. You implement `deliver` in the two subclasses."""

    def __init__(self, store: TxStore, clock: SimClock | None = None, retention_s: float = 86_400,
                 balance: int = 100, account: str = "A"):
        self.store, self.clock, self.retention_s = store, clock or SimClock(), retention_s
        if store.get("account", account) is None:
            store.put("account", account, {"balance": balance})

    def balance(self, account: str = "A") -> int:
        return self.store.get("account", account)["balance"]

    def lookup(self, table: str, request: Request) -> dict | None:
        """Query by key. `table` is "idem" or "ledger"."""
        return self.store.get(table, request.record_id)

    def purge(self) -> int:
        """Drop idem records with age > retention_s; return how many. Ledger stays."""
        raise NotImplementedError("HINT: compare each record's `at` with the clock")

    def deliver(self, request: Request):
        raise NotImplementedError


class AtomicReceiver(Receiver):
    """Lesson 14.2 transaction. In this order, all in ONE transaction:
      1. epoch < meta epoch          -> STALE_EPOCH (equal is accepted)
      2. idem record exists: same intent hash -> REPLAYED stored receipt,
                             other hash       -> KEY_CONFLICT; change nothing
      3. otherwise debit, write idem and ledger, raise the meta epoch -> APPLIED
    Only the idem table deduplicates deliveries. The ledger is a second record for
    recovery to consult (recovery.py)."""

    def deliver(self, request: Request):
        raise NotImplementedError("HINT: which reads and writes must be one unit?")


class CheckThenActReceiver(Receiver):
    """The naive contrast: same answers when calls arrive one at a time, but it reads
    the key with one operation and then debits and writes the records with separate
    autocommitted operations. Debit with `store.add("account", name, "balance", -n)`,
    the equivalent of `balance = balance - n` in SQL."""

    def deliver(self, request: Request):
        raise NotImplementedError("HINT: get, yield, decide, yield, add ...")
