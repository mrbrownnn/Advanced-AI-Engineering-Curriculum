"""Transactional outbox and consumer inbox. Lesson 14.2.

Tables: orders[id], outbox[id] {"payload", "sent"}, inbox[id], attempts[id], dead[id].
A message is {"id": order_id, "payload": {...}}.
"""
from __future__ import annotations

from typing import Callable

from sim import Broker, TxStore


def place_order(store: TxStore, order_id: str, payload: dict) -> None:
    """Write orders[order_id] and its outbox row atomically. Calling again is a no-op."""
    raise NotImplementedError("HINT: one local transaction holds the domain change and the intent")


def relay(store: TxStore, broker: Broker) -> int:
    """Publish every unsent row (in id order) and mark it sent; return how many.

    May crash anywhere and be called again. It may publish twice; it must never lose."""
    raise NotImplementedError("HINT: which order of publish and mark loses nothing?")


def outbox_lag(store: TxStore) -> int:
    """Number of rows not yet marked sent."""
    raise NotImplementedError("HINT: count")


class Consumer:
    def __init__(self, store: TxStore, handler: Callable, max_attempts: int = 3):
        self.store, self.handler, self.max_attempts = store, handler, max_attempts

    def receive(self, message: dict) -> str:
        """Return one of:
          "applied"        handler(tx, payload) and the inbox record committed together
          "duplicate"      already in the inbox, or already dead-lettered
          "retry"          handler raised ValueError; the attempt is counted durably
                           and the handler's writes are discarded
          "dead_lettered"  that was attempt number max_attempts; store it in `dead`
        A poison message must not block the messages behind it."""
        raise NotImplementedError("HINT: the inbox check and the effect share a transaction")
