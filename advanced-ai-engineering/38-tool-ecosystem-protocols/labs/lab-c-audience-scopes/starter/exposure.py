"""Scope-seconds (CLM-061). Fill the TODOs.

grants: list of {"scopes": [...], "issued_at": s, "expires_at": s}, oldest first.
"""
from __future__ import annotations


def scope_seconds(intervals) -> float:
    """intervals: (number_of_scopes, duration_s) pairs."""
    raise NotImplementedError("HINT: TODO")


def current_token_exposure(grants: list[dict], end_s: float) -> float:
    """The lesson's accounting: at each moment count only the newest token, until
    end_s. A token stops counting when it expires or is replaced."""
    raise NotImplementedError("HINT: TODO")


def all_tokens_exposure(grants: list[dict]) -> float:
    """Count every issued token for its whole lifetime (nothing is revoked)."""
    raise NotImplementedError("HINT: TODO: what happens to the old token after step-up?")
