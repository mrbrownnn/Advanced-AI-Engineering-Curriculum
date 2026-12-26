"""Measurements over traces. You write these."""
from __future__ import annotations

from config import Config, Output, uniform  # noqa: F401
from pipeline import verify  # noqa: F401

NO_CHECK, BAD_CHECK = "no_or_incomplete_verification", "incorrect_verification"


def success_rate(traces) -> float:
    """Share of traces with every stage right at the end."""
    raise NotImplementedError("HINT: Trace.success")


def catch_rate(traces) -> float:
    """Among checked producer errors (first output wrong, verdict not None), the share
    rejected. ValueError if there are none."""
    raise NotImplementedError("HINT: the denominator is errors, not checks")


def planted_catch_rate(cfg: Config, n: int) -> float:
    """Catch rate of cfg.verifier on n errors inserted by hand. Error i is "field" when
    uniform(cfg.seed, "planted", i, "type") < cfg.field_share. Use verify(..., planted=True)."""
    raise NotImplementedError("HINT: fresh draws per planted error")


def implied_rho(natural: float, planted: float) -> float:
    """Correlation implied by the two catch rates, from Lesson 37.4's v * (1 - rho).

    ValueError if the planted rate is zero."""
    raise NotImplementedError("HINT: solve natural = planted * (1 - rho)")


def amplification(traces, sas_success: float, sas_errors_per_task: float) -> tuple[float, float]:
    """(task-level, trace-level).

    task-level: MAS failure rate / SAS failure rate (Lesson 37.4).
    trace-level: wrong outputs per MAS trace, INCLUDING caught ones and wrong retries,
    / SAS errors per task.
    """
    raise NotImplementedError("HINT: an error that was caught still appears in the trace")


def mast_code(trace) -> str | None:
    """MAST label of a failed trace (None for a success), taken at the first stage whose
    final output is wrong:

    - the verifier accepted a wrong output it claims to check: BAD_CHECK;
    - nobody checked it: NO_CHECK. That covers no verifier, a wrong retry, and a
      deterministic checker facing an error that is not of type "field".
    """
    raise NotImplementedError("HINT: did anything actually look at the bad output?")


def mast_counts(traces) -> dict[str, int]:
    """Label -> number of failed traces."""
    raise NotImplementedError("HINT: count mast_code over the traces")


def cohen_kappa(a: list, b: list) -> float:
    """Agreement of two coders beyond chance. 1.0 if chance agreement is 1.
    ValueError for empty or unequal lists."""
    raise NotImplementedError("HINT: (observed - chance) / (1 - chance)")
