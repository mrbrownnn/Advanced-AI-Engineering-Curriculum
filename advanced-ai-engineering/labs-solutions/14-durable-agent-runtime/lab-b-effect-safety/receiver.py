"""Reference: atomic and check-then-act receivers."""
from __future__ import annotations

import hashlib
import json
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
    status: str
    receipt: str | None = None


def intent_hash(intent: dict) -> str:
    return hashlib.sha256(json.dumps(intent, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Receiver:
    def __init__(self, store: TxStore, clock: SimClock | None = None, retention_s: float = 86_400,
                 balance: int = 100, account: str = "A"):
        self.store, self.clock, self.retention_s = store, clock or SimClock(), retention_s
        if store.get("account", account) is None:
            store.put("account", account, {"balance": balance})

    def balance(self, account: str = "A") -> int:
        return self.store.get("account", account)["balance"]

    def lookup(self, table: str, request: Request) -> dict | None:
        return self.store.get(table, request.record_id)

    def purge(self) -> int:
        def run(tx):
            old = [k for k, v in tx.rows("idem").items() if self.clock.now() - v["at"] > self.retention_s]
            for k in old:
                tx.delete("idem", k)
            return len(old)
        return self.store.transaction(run, "purge")

    def deliver(self, request: Request):
        raise NotImplementedError


class AtomicReceiver(Receiver):
    def deliver(self, request: Request):
        def apply(tx):
            epoch = tx.get("meta", "epoch") or 0
            if request.epoch < epoch:
                return Response("STALE_EPOCH")
            digest = intent_hash(request.intent)
            seen = tx.get("idem", request.record_id)
            if seen:
                if seen["hash"] != digest:
                    return Response("KEY_CONFLICT")
                return Response("REPLAYED", seen["receipt"])
            receipt = f"r-{len(tx.rows('ledger')) + 1}"
            balance = tx.get("account", request.account)["balance"]
            tx.put("account", request.account, {"balance": balance - request.amount})
            tx.put("idem", request.record_id, {"hash": digest, "receipt": receipt, "at": self.clock.now()})
            tx.put("ledger", request.record_id, {"hash": digest, "receipt": receipt})
            tx.put("meta", "epoch", request.epoch)
            return Response("APPLIED", receipt)

        yield
        return self.store.transaction(apply)


class CheckThenActReceiver(Receiver):
    def deliver(self, request: Request):
        yield
        epoch = self.store.get("meta", "epoch") or 0
        if request.epoch < epoch:
            return Response("STALE_EPOCH")
        digest = intent_hash(request.intent)
        yield
        seen = self.store.get("idem", request.record_id)
        if seen:
            if seen["hash"] != digest:
                return Response("KEY_CONFLICT")
            return Response("REPLAYED", seen["receipt"])
        yield
        self.store.add("account", request.account, "balance", -request.amount)
        yield
        receipt = f"r-{len(self.store.rows('ledger')) + 1}"
        yield
        self.store.put("idem", request.record_id, {"hash": digest, "receipt": receipt, "at": self.clock.now()})
        yield
        self.store.put("ledger", request.record_id, {"hash": digest, "receipt": receipt})
        yield
        self.store.put("meta", "epoch", request.epoch)
        return Response("APPLIED", receipt)
