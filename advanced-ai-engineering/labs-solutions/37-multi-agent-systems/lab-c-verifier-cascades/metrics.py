"""Reference: measurements over traces."""
from __future__ import annotations

from collections import Counter

from config import Config, Output, uniform
from pipeline import verify

NO_CHECK, BAD_CHECK = "no_or_incomplete_verification", "incorrect_verification"


def success_rate(traces) -> float:
    return sum(t.success for t in traces) / len(traces)


def catch_rate(traces) -> float:
    checked = [s for t in traces for s in t.stages if s.first.wrong and s.accepted is not None]
    if not checked:
        raise ValueError("no checked errors")
    return sum(not s.accepted for s in checked) / len(checked)


def planted_catch_rate(cfg: Config, n: int) -> float:
    caught = 0
    for i in range(n):
        key = (cfg.seed, "planted", i)
        kind = "field" if uniform(*key, "type") < cfg.field_share else "reasoning"
        caught += not verify(cfg, Output(True, kind), uniform(*key, "blind"), uniform(*key, "catch"),
                             planted=True)
    return caught / n


def implied_rho(natural: float, planted: float) -> float:
    if planted <= 0:
        raise ValueError("a verifier that catches no planted error gives no estimate")
    return 1 - natural / planted


def amplification(traces, sas_success: float, sas_errors_per_task: float) -> tuple[float, float]:
    errors = sum(s.first.wrong + (s.retried is not None and s.retried.wrong)
                 for t in traces for s in t.stages)
    return ((1 - success_rate(traces)) / (1 - sas_success),
            errors / len(traces) / sas_errors_per_task)


def mast_code(trace) -> str | None:
    for s in trace.stages:
        if not s.final.wrong:
            continue
        if s.accepted is True:
            if trace.verifier == "deterministic" and s.first.error_type != "field":
                return NO_CHECK
            return BAD_CHECK
        return NO_CHECK
    return None


def mast_counts(traces) -> dict[str, int]:
    return dict(Counter(c for c in map(mast_code, traces) if c))


def cohen_kappa(a: list, b: list) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("two equal, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    chance = sum(a.count(label) * b.count(label) for label in set(a) | set(b)) / n**2
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
