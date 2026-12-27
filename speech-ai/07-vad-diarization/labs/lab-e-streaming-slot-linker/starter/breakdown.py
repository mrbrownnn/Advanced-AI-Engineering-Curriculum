"""DER split at the slot cap (LAB E). You write this file.

A session is a dict with "speakers" (true count) and "miss", "fa", "confusion", "total" in
speaker-seconds.
"""
from __future__ import annotations

PARTS = ("miss", "fa", "confusion")


def pooled(sessions) -> dict:
    """{"miss", "fa", "confusion", "der"} as shares of the reference speaker time of all sessions together."""
    raise NotImplementedError("HINT: a long session must weigh more than a short one.")


def split_at_cap(sessions, slots: int) -> tuple[dict, dict]:
    """(pooled result of sessions with speakers <= slots, pooled result of those above)."""
    raise NotImplementedError("HINT: exactly `slots` speakers still fit.")


def increase_shares(below: dict, above: dict) -> dict:
    """For each part: its increase from below to above, divided by the increase in DER.

    The three shares add up to 1. A part that fell has a negative share. Raise ValueError
    when DER did not increase.
    """
    raise NotImplementedError("HINT: differences first, then one division.")


def error_floor(ref_counts, slots: int) -> float:
    """Smallest possible confusion share for one label per slot: 1 - (time of the `slots` most talkative) / all time.

    ref_counts is the speaking time per true speaker. A diarizer with `slots` fixed names can
    name at most that many people correctly. Overlap and activity errors are ignored.
    """
    raise NotImplementedError("HINT: how many reference speakers can a one-to-one mapping reach?")
