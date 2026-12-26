"""Checkpoints for long histories, contributed by a teammate. It runs; review it by measuring.

A background task tails the history a page at a time and saves its state so that
recovery does not have to fold from e1. `reducer(state, event) -> state` is passed in.
"""
from __future__ import annotations

from sim import History


class CheckpointStore:
    """Durable single slot. Saving is atomic."""

    def __init__(self):
        self.upto, self.state = 0, {}

    def save(self, history: History, upto: int, state: dict) -> None:
        history.inj.point("before:checkpoint")
        self.upto, self.state = upto, dict(state)
        history.inj.point("after:checkpoint")


class Tailer:
    """In-memory view. A restart builds a new one from the last checkpoint."""

    def __init__(self, store: CheckpointStore, reducer, page: int = 3):
        self.reducer, self.page = reducer, page
        self.state, self.applied = dict(store.state), store.upto

    def poll(self, history: History) -> None:
        for event in history.events[self.applied:self.applied + self.page]:
            self.state = self.reducer(self.state, event)
            self.applied += 1


def checkpoint(history: History, store: CheckpointStore, tailer: Tailer) -> None:
    tailer.poll(history)
    store.save(history, len(history.events), tailer.state)


def recover(history: History, store: CheckpointStore, reducer) -> dict:
    state = dict(store.state)
    for event in history.events[store.upto:]:
        state = reducer(state, event)
    return state
