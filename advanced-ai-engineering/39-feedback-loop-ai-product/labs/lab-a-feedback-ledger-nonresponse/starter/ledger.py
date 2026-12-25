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
    raise NotImplementedError("HINT: Start from the exposures, not the events. Decide what was readable at close_h before anything else.")


def rates(exposures: int, up: int, down: int) -> dict[str, float]:
    """Keys share_up, r_up, r_down, r_resp (Lesson 39.1).

    Raises ValueError if exposures <= 0 or up + down > exposures.
    share_up is NaN when nobody responded.
    """
    raise NotImplementedError("HINT: Lesson 39.1 formulas; reject counts that cannot come from these exposures.")


def missing_at_close(exposures, events, close_h: float) -> float:
    """Fraction of thumbed exposures that the ledger at `close_h` does not yet show.

    Denominator: exposures that have a thumb once every event has been ingested.
    Returns 0.0 if that set is empty.
    """
    raise NotImplementedError("HINT: Compare the ledger at close_h with the ledger once everything has arrived.")


def regen_gap(rows: list[Row], truth: dict[str, bool], stratum: str) -> float:
    """P(regenerated | unsatisfied) - P(regenerated | satisfied) inside one stratum.

    `truth` plays the role of an adjudicated sample: trace_id -> satisfied.
    Rows without a truth label are ignored. Raises ValueError if either class is empty.
    """
    raise NotImplementedError("HINT: Two rates with two different denominators, inside one stratum.")
