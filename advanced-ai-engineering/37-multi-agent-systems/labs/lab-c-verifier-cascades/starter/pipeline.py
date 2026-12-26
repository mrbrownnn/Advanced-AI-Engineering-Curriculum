"""The k-stage pipeline: producer, optional verifier, one retry. You write this.

Every random number comes from `uniform(cfg.seed, task_id, stage, purpose)` so that a run
repeats exactly and two verifier types see the SAME producer outputs.
"""
from __future__ import annotations

from config import VERIFIERS, Config, Output, Stage, Trace, uniform  # noqa: F401


def p_end(p: float, k: int) -> float:
    """End-to-end success of k independent stages (Lesson 37.4)."""
    raise NotImplementedError("HINT: all k stages must succeed")


def p_eff(p: float, v: float, rho: float = 0.0) -> float:
    """Per-stage success after verification and retry; rho shrinks the catch rate."""
    raise NotImplementedError("HINT: a stage fails only if an error happens AND is missed")


def produce(u_error: float, u_type: float, p_wrong: float, field_share: float) -> Output:
    """Wrong when u_error < p_wrong. A wrong output is "field" when u_type < field_share,
    otherwise "reasoning". A right output has error_type None."""
    raise NotImplementedError("HINT: two independent uniforms, two decisions")


def verify(cfg: Config, output: Output, u_blind: float, u_catch: float, planted: bool = False) -> bool:
    """True = accept. ValueError if cfg.verifier is "none" or unknown.

    - A right output is always accepted (no false rejects in this model).
    - "deterministic": rejects exactly the errors of type "field".
    - LLM verifiers: with chance rho (cfg.rho_same or cfg.rho_diff, tested as u_blind < rho)
      they share the producer's blind spot and accept. Otherwise they reject when
      u_catch < cfg.v.
    - planted=True: the error was inserted by hand, not made by the producer, so there is
      no shared blind spot.
    """
    raise NotImplementedError("HINT: which errors can this verifier not see at all?")


def run_task(cfg: Config, task_id: int) -> Trace:
    """Run cfg.k stages (numbered from 0). ValueError for an unknown verifier.

    Producer error rate is cfg.error_prob(task_id). With a verifier, a rejected output is
    retried ONCE; the retry is wrong with probability 1 - cfg.retry_success and is not
    checked again. A wrong earlier stage does not change later stages; the task fails.
    """
    raise NotImplementedError("HINT: each stage needs its own draws for every purpose")
