"""Retry economics for a mixture of task classes (Lesson 22.1)."""
from __future__ import annotations


def retry_economics(classes: list[tuple[float, float]], cap: int) -> tuple[float, float]:
    attempts = sum(share * sum((1 - p) ** i for i in range(cap)) for share, p in classes)
    success = sum(share * (1 - (1 - p) ** cap) for share, p in classes)
    return attempts, success


def marginal_attempts_per_success(classes, cap_from: int, cap_to: int) -> float | None:
    a0, s0 = retry_economics(classes, cap_from)
    a1, s1 = retry_economics(classes, cap_to)
    return (a1 - a0) / (s1 - s0) if s1 - s0 > 1e-12 else None
