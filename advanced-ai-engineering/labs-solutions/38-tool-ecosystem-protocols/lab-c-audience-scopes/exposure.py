"""Reference scope-seconds."""
from __future__ import annotations


def scope_seconds(intervals):
    return sum(n * dt for n, dt in intervals)


def current_token_exposure(grants, end_s):
    total = 0.0
    for i, g in enumerate(grants):
        stop = min(end_s, g["expires_at"], grants[i + 1]["issued_at"] if i + 1 < len(grants) else end_s)
        total += len(g["scopes"]) * max(0.0, stop - g["issued_at"])
    return total


def all_tokens_exposure(grants):
    return sum(len(g["scopes"]) * (g["expires_at"] - g["issued_at"]) for g in grants)
