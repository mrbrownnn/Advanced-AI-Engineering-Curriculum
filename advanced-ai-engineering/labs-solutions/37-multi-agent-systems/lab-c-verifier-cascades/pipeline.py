"""Reference: the k-stage pipeline."""
from __future__ import annotations

from config import VERIFIERS, Config, Output, Stage, Trace, uniform


def p_end(p: float, k: int) -> float:
    return p ** k


def p_eff(p: float, v: float, rho: float = 0.0) -> float:
    return 1 - (1 - p) * (1 - v * (1 - rho))


def produce(u_error: float, u_type: float, p_wrong: float, field_share: float) -> Output:
    if u_error >= p_wrong:
        return Output(False)
    return Output(True, "field" if u_type < field_share else "reasoning")


def verify(cfg: Config, output: Output, u_blind: float, u_catch: float, planted: bool = False) -> bool:
    if cfg.verifier not in VERIFIERS or cfg.verifier == "none":
        raise ValueError(f"no verifier to run: {cfg.verifier!r}")
    if not output.wrong:
        return True
    if cfg.verifier == "deterministic":
        return output.error_type != "field"
    rho = cfg.rho_same if cfg.verifier == "same_context" else cfg.rho_diff
    if not planted and u_blind < rho:
        return True
    return not u_catch < cfg.v


def run_task(cfg: Config, task_id: int) -> Trace:
    if cfg.verifier not in VERIFIERS:
        raise ValueError(f"unknown verifier {cfg.verifier!r}")
    p_wrong, stages = cfg.error_prob(task_id), []
    for j in range(cfg.k):
        key = (cfg.seed, task_id, j)
        first = produce(uniform(*key, "error"), uniform(*key, "type"), p_wrong, cfg.field_share)
        accepted, retried = None, None
        if cfg.verifier != "none":
            accepted = verify(cfg, first, uniform(*key, "blind"), uniform(*key, "catch"))
            if not accepted:
                retried = produce(uniform(*key, "retry"), uniform(*key, "retry-type"),
                                  1 - cfg.retry_success, cfg.field_share)
        stages.append(Stage(j, first, accepted, retried))
    return Trace(task_id, cfg.verifier, tuple(stages))
