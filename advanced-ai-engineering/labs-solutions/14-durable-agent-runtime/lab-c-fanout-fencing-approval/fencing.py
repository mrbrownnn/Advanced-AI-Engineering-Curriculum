"""Reference: fencing at the resource."""
from __future__ import annotations

from parties import LeaseService
from sim import TxStore


class FencedResource:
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

    def _apply(self, epoch: int, add: list) -> str:
        def run(tx):
            row = tx.get("resource", self.name)
            if self.enforce and epoch < row["last_epoch"]:
                return "STALE_EPOCH"
            tx.put("resource", self.name, {"last_epoch": max(epoch, row["last_epoch"]),
                                           "values": row["values"] + add})
            return "accepted"
        return self.store.transaction(run, "fence")

    def write(self, epoch: int, value) -> str:
        return self._apply(epoch, [value])

    def register(self, epoch: int) -> str:
        return self._apply(epoch, [])


def take_over(lease: LeaseService, worker: str, resources: list[FencedResource], barrier: bool = True) -> int:
    epoch = lease.grant(worker)
    if barrier:
        for resource in resources:
            resource.register(epoch)
    return epoch
