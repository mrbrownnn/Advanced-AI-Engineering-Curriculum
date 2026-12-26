"""Closed-form step accounting (Lessons 27.5-27.6). Reference."""
from __future__ import annotations


def gen_seconds(lengths, rate: float) -> float:
    return max(lengths) / rate


def slot_utilization(lengths) -> float:
    return sum(lengths) / (len(lengths) * max(lengths))


def step_table(stages: dict) -> dict:
    total = sum(stages.values())
    return {"total": total, "fraction": {k: v / total for k, v in stages.items()}}


def sync_seconds(model_bytes: float, bytes_per_s: float) -> float:
    return model_bytes / bytes_per_s


def can_start(n_r: int, version: int, batch: int, eta: int) -> bool:
    return (n_r - 1) // batch <= version + eta


def overlong_penalty(length: int, max_len: int, cache: int) -> float:
    return max(min((max_len - cache - length) / cache, 0.0), -1.0)
