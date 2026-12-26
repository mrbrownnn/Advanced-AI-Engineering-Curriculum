"""Reference release gate."""
from __future__ import annotations

from dataclasses import dataclass

from engine import run_task
from replay import NondeterminismError, replay
from sim import History, World


@dataclass(frozen=True)
class Row:
    history_id: str
    version: int
    state: str
    replay_ok: bool
    divergence_at: int | None
    final_events: int | None
    supported: bool


@dataclass
class Decision:
    allow: bool
    stranded: list[str]
    stranded_fraction: float


def check_history(entry: dict, candidate, limit: int) -> Row:
    ident = (entry["id"], entry["version"], entry["state"])
    try:
        replay(candidate, entry["events"], World())
    except NondeterminismError as error:
        return Row(*ident, False, error.position, None, False)
    copy = History.from_events(entry["events"])
    run_task(candidate, copy, World())
    size = len(copy.events)
    return Row(*ident, True, None, size, size <= limit)


def release_decision(rows: list[Row], routing: dict[int, str]) -> Decision:
    stranded = [r.history_id for r in rows
                if routing.get(r.version, "candidate") == "candidate" and not r.supported]
    return Decision(not stranded, stranded, len(stranded) / len(rows) if rows else 0.0)


def can_retire(version: int, runs: list[dict]) -> bool:
    return not any(r["version"] == version and (r["open"] or r["needs_code"]) for r in runs)
