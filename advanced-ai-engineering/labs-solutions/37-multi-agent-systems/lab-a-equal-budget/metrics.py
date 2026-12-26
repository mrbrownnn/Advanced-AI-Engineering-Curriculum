"""Reference: measurements over offered tasks."""
from __future__ import annotations

import math

Z = 1.96


def cost_per_success(tokens: list[int], successes: list[bool], usd_per_token: float) -> float:
    wins = sum(successes)
    return math.inf if wins == 0 else sum(tokens) * usd_per_token / wins


def independent_diff(k_a: int, n_a: int, k_b: int, n_b: int) -> tuple[float, float, float]:
    a, b = k_a / n_a, k_b / n_b
    se = math.sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b)
    return a - b, a - b - Z * se, a - b + Z * se


def paired_diff(a: list[bool], b: list[bool]) -> tuple[float, float, float]:
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired arms need the same tasks, at least two")
    d = [int(x) - int(y) for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1) / n)
    return mean, mean - Z * se, mean + Z * se


def critical_path(plan_s: float, worker_s: list[float], synth_s: float, parallel: bool) -> float:
    return plan_s + (max(worker_s) if parallel else sum(worker_s)) + synth_s


def debate_input_tokens(n: int, rounds: int, q: int, a: int) -> int:
    return n * (rounds + 1) * q + n * n * rounds * a


def summarize(outcomes: list, usd_per_token: float = 5e-6) -> dict:
    n = len(outcomes)
    if n == 0:
        raise ValueError("no offered tasks")
    tokens = [o.tokens for o in outcomes]
    ok = [o.success for o in outcomes]
    success = sum(ok) / n
    mean_tokens = sum(tokens) / n
    return {
        "offered": n,
        "success": success,
        "tokens_per_task": mean_tokens,
        "requested_tokens_per_task": sum(
            c.tokens - c.thinking + c.requested_thinking for o in outcomes for c in o.calls) / n,
        "calls_per_task": sum(len(o.calls) for o in outcomes) / n,
        "success_per_1k_tokens": success / (mean_tokens / 1000),
        "cost_per_success": cost_per_success(tokens, ok, usd_per_token),
        "wall_s": sum(o.wall_s for o in outcomes) / n,
    }
