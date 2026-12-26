"""Run settings, record types and reproducible draws. Provided: do not edit."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

VERIFIERS = ("none", "same_context", "different_context", "deterministic")


def uniform(*key) -> float:
    """A reproducible uniform [0, 1) number for a key. Same key, same number."""
    h = hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


@dataclass(frozen=True)
class Config:
    k: int = 6                  # stages in the pipeline
    p: float = 0.9              # mean per-stage success of the producer
    verifier: str = "none"
    v: float = 0.7              # catch rate of an LLM verifier on an error it can see
    rho_same: float = 0.6       # chance a same-context verifier shares the blind spot
    rho_diff: float = 0.2       # the same for a different-context verifier
    field_share: float = 0.4    # share of errors that break the one checkable field
    spread: float = 0.0         # tasks are easy or hard: error rate (1-p)*(1 -/+ spread)
    retry_success: float = 1.0  # chance the single retry after a rejection is right
    seed: int = 0

    def error_prob(self, task_id: int) -> float:
        hard = uniform(self.seed, task_id, "hard") < 0.5
        return (1 - self.p) * (1 + self.spread if hard else 1 - self.spread)


@dataclass(frozen=True)
class Output:
    wrong: bool
    error_type: str | None = None   # "field" or "reasoning" when wrong


@dataclass(frozen=True)
class Stage:
    stage: int
    first: Output
    accepted: bool | None           # None when there is no verifier
    retried: Output | None = None

    @property
    def final(self) -> Output:
        return self.first if self.retried is None else self.retried


@dataclass(frozen=True)
class Trace:
    task_id: int
    verifier: str
    stages: tuple[Stage, ...]

    @property
    def success(self) -> bool:
        return not any(s.final.wrong for s in self.stages)
