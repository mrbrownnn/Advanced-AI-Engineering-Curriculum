"""Reference: outbox relay and consumer inbox."""
from __future__ import annotations

from typing import Callable

from sim import Broker, TxStore


def place_order(store: TxStore, order_id: str, payload: dict) -> None:
    def run(tx):
        if tx.get("orders", order_id) is None:
            tx.put("orders", order_id, payload)
            tx.put("outbox", order_id, {"payload": payload, "sent": False})
    store.transaction(run, "order")


def relay(store: TxStore, broker: Broker) -> int:
    count = 0
    for order_id, row in sorted(store.rows("outbox").items()):
        if not row["sent"]:
            broker.publish({"id": order_id, "payload": row["payload"]})
            store.put("outbox", order_id, {**row, "sent": True})
            count += 1
    return count


def outbox_lag(store: TxStore) -> int:
    return sum(not row["sent"] for row in store.rows("outbox").values())


class Consumer:
    def __init__(self, store: TxStore, handler: Callable, max_attempts: int = 3):
        self.store, self.handler, self.max_attempts = store, handler, max_attempts

    def receive(self, message: dict) -> str:
        mid = message["id"]

        def apply(tx):
            if tx.get("inbox", mid) or tx.get("dead", mid):
                return "duplicate"
            self.handler(tx, message["payload"])
            tx.put("inbox", mid, True)
            return "applied"

        def count_failure(tx):
            attempts = (tx.get("attempts", mid) or 0) + 1
            tx.put("attempts", mid, attempts)
            if attempts >= self.max_attempts:
                tx.put("dead", mid, message)
                return "dead_lettered"
            return "retry"

        try:
            return self.store.transaction(apply, "consume")
        except ValueError:
            return self.store.transaction(count_failure, "poison")
