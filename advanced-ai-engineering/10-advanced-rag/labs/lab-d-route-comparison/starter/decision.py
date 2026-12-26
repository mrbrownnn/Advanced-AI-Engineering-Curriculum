"""Hard constraints first, utility second (Lesson 10.6). You write all five functions."""
from __future__ import annotations

from dataclasses import dataclass

from measure import Metrics  # noqa: F401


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
    """Failed constraints, in this order: "access", "stale", "latency", "quality".

    A value exactly at its limit passes.
    """
    raise NotImplementedError("HINT: four independent pass/fail checks")


def utility(m: Metrics, lambda_l: float, lambda_c: float) -> float:
    """U = Q - lambda_l * L - lambda_c * C, with L in seconds and C in USD per request."""
    raise NotImplementedError("HINT: every term must come out unitless")


def select_route(metrics: dict[str, Metrics], c: Constraints, lambda_l: float, lambda_c: float) -> Decision:
    """Reject infeasible routes, then pick the highest utility. Break ties by lower cost, then name."""
    raise NotImplementedError("HINT: can a rejected route's utility influence the choice?")


def tie_lambda_c(a: Metrics, b: Metrics, lambda_l: float) -> float | None:
    """The cost weight at which a and b have equal utility, with lambda_l held fixed.

    None if their costs are equal, or if the tie would need a negative weight.
    """
    raise NotImplementedError("HINT: write U_a = U_b and solve for the cost weight")


def choose(signal: float, corpus_tokens: int, threshold: float, max_lc_tokens: int) -> str:
    """Router for the hybrid route: "rag" or "long_context".

    Trust retrieval when signal >= threshold. Otherwise fall back to long context, unless the
    eligible corpus exceeds max_lc_tokens; then stay on RAG.
    """
    raise NotImplementedError("HINT: decide what the fallback of the fallback is")
