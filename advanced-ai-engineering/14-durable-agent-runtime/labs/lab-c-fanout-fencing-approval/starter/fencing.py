"""Fencing at the protected resource. Lesson 14.3."""
from __future__ import annotations

from parties import LeaseService
from sim import TxStore


class FencedResource:
    """A resource that remembers the last epoch it accepted, durably.

    `enforce=False` is the unprotected contrast: it accepts every write."""

    def __init__(self, store: TxStore, name: str = "r", last_epoch: int = 6, enforce: bool = True):
        self.store, self.name, self.enforce = store, name, enforce
        if store.get("resource", name) is None:
            store.put("resource", name, {"last_epoch": last_epoch, "values": []})

    @property
    def last_epoch(self) -> int:
        return self.store.get("resource", self.name)["last_epoch"]

    @property
    def values(self) -> list:
        return self.store.get("resource", self.name)["values"]

    def write(self, epoch: int, value) -> str:
        """Append `value`. Returns "accepted" or "STALE_EPOCH". Check and write are
        one atomic step."""
        raise NotImplementedError("HINT: one owner sends many writes under one epoch")

    def register(self, epoch: int) -> str:
        """Barrier write: record the epoch, append nothing."""
        raise NotImplementedError("HINT: same acceptance rule as write")


def take_over(lease: LeaseService, worker: str, resources: list[FencedResource], barrier: bool = True) -> int:
    """Grant the lease to `worker` and return the new epoch. With `barrier`, every
    resource has seen that epoch before this returns."""
    raise NotImplementedError("HINT: what has each resource seen when the new owner starts work?")
