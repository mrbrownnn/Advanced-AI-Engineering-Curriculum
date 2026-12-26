"""State-aware rollback (Lesson 17.6)."""
from __future__ import annotations

from system import NEW, OLD


def convert(record: dict) -> dict | None:
    """Turn an order_v4 record into order_v3 without losing information.

    order_v3 has no place for more than one refund split: return None then.
    A record that is already order_v3 is returned unchanged. The input is not
    modified.
    """
    raise NotImplementedError("HINT: what can the old schema not express?")


def rollback(system, old: str = OLD, new: str = NEW) -> dict:
    """Roll the service back so that the old version can read everything, including
    after all remaining traffic has finished.

    Convert what can be converted, quarantine the rest, hand over sessions pinned to
    `new`, and append one ledger entry with system.log.

    Returns {"converted": [ids], "quarantined": [ids], "repinned": [session ids]}.
    """
    raise NotImplementedError("HINT: think about everything that can still write after you start")
