"""Rollback used by the on-call script."""
from __future__ import annotations

from rollback import rollback
from system import NEW, OLD


def run_rollback(system) -> dict:
    """Roll back to the old version and report what was repaired."""
    return rollback(system, OLD, NEW)
