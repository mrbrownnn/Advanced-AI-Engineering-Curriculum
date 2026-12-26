"""Synthetic gateway -> orchestrator -> provider/tool traffic. Provided plumbing.

Times are seconds on one simulated clock. Nothing here touches a network.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

MODEL = "toy-model"


@dataclass(frozen=True)
class Attempt:
    start: float
    end: float
    outcome: str          # "ok" | "error" | "cancelled"
    output_tokens: int    # tokens received in this attempt (partial if cancelled)


@dataclass(frozen=True)
class Request:
    request_id: str
    start: float
    end: float
    attempts: tuple       # one or more Attempt, in order
    terminal: str         # "ok" | "error" | "cancelled"
    tool_call: bool
    input_tokens: int
    prompt: str
    output: str           # partial text if cancelled, "" if failed


def new_id(*parts, length: int = 16) -> str:
    """Deterministic lowercase-hex id. length=32 for trace ids, 16 for span ids."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:length]


def generate(n: int, seed: int = 0, retry_rate: float = 0.15, cancel_rate: float = 0.05,
             tool_rate: float = 0.3) -> list:
    rng = random.Random(seed)
    out, t = [], 0.0
    for i in range(n):
        t += rng.expovariate(20.0)
        clock, attempts = t + 0.01, []
        if rng.random() < retry_rate:
            d = rng.uniform(0.2, 0.8)
            attempts.append(Attempt(clock, clock + d, "error", 0))
            clock += d + 0.05
        u = rng.random()
        outcome = "cancelled" if u < cancel_rate else "error" if u < cancel_rate + 0.03 else "ok"
        full = rng.randint(20, 300)
        tokens = {"ok": full, "error": 0, "cancelled": rng.randint(1, full)}[outcome]
        d = rng.uniform(0.5, 3.0)
        attempts.append(Attempt(clock, clock + d, outcome, tokens))
        out.append(Request(
            request_id=f"req-{seed}-{i:05d}", start=t, end=clock + d + 0.01,
            attempts=tuple(attempts), terminal=outcome, tool_call=rng.random() < tool_rate,
            input_tokens=rng.randint(50, 2000),
            prompt="prompt " * rng.randint(20, 400), output="tok " * tokens))
    return out
