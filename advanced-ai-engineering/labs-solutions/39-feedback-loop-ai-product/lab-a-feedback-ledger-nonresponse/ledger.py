"""Feedback ledger: join asynchronous feedback rows to the exposure log."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Row:
    """One exposure after the join."""
    trace_id: str
    user_id: str
    stratum: str
    thumb: str | None      # "up", "down" or None
    regenerated: bool


def build_ledger(exposures, events, close_h: float) -> list[Row]:
    """One Row per exposure, using only what was readable at `close_h`.

    Contract:
    - exactly one Row per exposure, in exposure order, including silent ones;
    - an event counts only if `ingest_h <= close_h`;
    - events naming an unknown trace are dropped;
    - at most one thumb per exposure: the latest action (`time_h`) wins,
      whatever order the rows arrive in; redelivered rows change nothing.
    """
    latest: dict[str, tuple] = {}
    regen: set[str] = set()
    for e in events:
        if e.ingest_h > close_h:
            continue
        if e.kind == "regenerate":
            regen.add(e.trace_id)
        elif e.trace_id not in latest or e.time_h > latest[e.trace_id][0]:
            latest[e.trace_id] = (e.time_h, e.kind)
    return [Row(x.trace_id, x.user_id, x.stratum, latest.get(x.trace_id, (0, None))[1],
                x.trace_id in regen) for x in exposures]


def rates(exposures: int, up: int, down: int) -> dict[str, float]:
    """Keys share_up, r_up, r_down, r_resp (Lesson 39.1).

    Raises ValueError if exposures <= 0 or up + down > exposures.
    share_up is NaN when nobody responded.
    """
    if exposures <= 0 or up + down > exposures:
        raise ValueError("counts do not fit the exposure denominator")
    n = up + down
    return {"share_up": up / n if n else float("nan"), "r_up": up / exposures,
            "r_down": down / exposures, "r_resp": n / exposures}


def missing_at_close(exposures, events, close_h: float) -> float:
    """Fraction of thumbed exposures that the ledger at `close_h` does not yet show.

    Denominator: exposures that have a thumb once every event has been ingested.
    Returns 0.0 if that set is empty.
    """
    final = build_ledger(exposures, events, float("inf"))
    now = build_ledger(exposures, events, close_h)
    total = sum(r.thumb is not None for r in final)
    seen = sum(r.thumb is not None for r in now)
    return (total - seen) / total if total else 0.0


def regen_gap(rows: list[Row], truth: dict[str, bool], stratum: str) -> float:
    """P(regenerated | unsatisfied) - P(regenerated | satisfied) inside one stratum.

    `truth` plays the role of an adjudicated sample: trace_id -> satisfied.
    Rows without a truth label are ignored. Raises ValueError if either class is empty.
    """
    n = {True: 0, False: 0}
    k = {True: 0, False: 0}
    for r in rows:
        if r.stratum == stratum and r.trace_id in truth:
            sat = truth[r.trace_id]
            n[sat] += 1
            k[sat] += r.regenerated
    if not n[True] or not n[False]:
        raise ValueError("need both satisfied and unsatisfied rows")
    return k[False] / n[False] - k[True] / n[True]
