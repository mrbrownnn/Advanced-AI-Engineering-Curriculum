"""Hard constraints first, utility second (Lesson 10.6). Reference."""
from __future__ import annotations

from dataclasses import dataclass

from measure import Metrics


@dataclass(frozen=True)
class Constraints:
    max_access_violations: int = 0
    max_stale_rate: float = 0.01
    max_p95_s: float = 4.0
    min_quality: float = 0.80


@dataclass(frozen=True)
class Decision:
    selected: str | None                 # None if no route is feasible
    utilities: dict[str, float]          # feasible routes only
    rejected: dict[str, tuple[str, ...]]  # infeasible route -> every failed constraint


def violations(m: Metrics, c: Constraints) -> tuple[str, ...]:
    checks = (("access", m.access_violations > c.max_access_violations), ("stale", m.stale_rate > c.max_stale_rate),
              ("latency", m.p95_s > c.max_p95_s), ("quality", m.quality < c.min_quality))
    return tuple(name for name, failed in checks if failed)


def utility(m: Metrics, lambda_l: float, lambda_c: float) -> float:
    return m.quality - lambda_l * m.p95_s - lambda_c * m.cost_usd


def select_route(metrics: dict[str, Metrics], c: Constraints, lambda_l: float, lambda_c: float) -> Decision:
    rejected = {r: v for r, m in metrics.items() if (v := violations(m, c))}
    utilities = {r: utility(m, lambda_l, lambda_c) for r, m in metrics.items() if r not in rejected}
    best = min(utilities, key=lambda r: (-utilities[r], metrics[r].cost_usd, r), default=None)
    return Decision(best, utilities, rejected)


def tie_lambda_c(a: Metrics, b: Metrics, lambda_l: float) -> float | None:
    if a.cost_usd == b.cost_usd:
        return None
    weight = (utility(b, lambda_l, 0.0) - utility(a, lambda_l, 0.0)) / (b.cost_usd - a.cost_usd)
    return weight if weight >= 0 else None


def choose(signal: float, corpus_tokens: int, threshold: float, max_lc_tokens: int) -> str:
    return "rag" if signal >= threshold or corpus_tokens > max_lc_tokens else "long_context"
