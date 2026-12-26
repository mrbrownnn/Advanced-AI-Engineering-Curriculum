"""Forward-recovery saga. Lesson 14.3.

Journal events (sim.History):
  IntentRecorded {key, action, compensation}  before the FIRST execute of that key;
                                             `compensation` is the registered compensating
                                             or forward-correction action, or None
  ActionResolved {key, status}               "ok" or "failed"
  SagaState      {state}                     "compensation_pending" and the final state
Keys are f"{saga_id}/{action}".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sim import History


@dataclass(frozen=True)
class StepSpec:
    action: str
    compensation: str | None = None   # can restore the business invariant
    correction: str | None = None     # step is irreversible; this forward action responds


@dataclass
class SagaResult:
    state: str                                              # see run_saga
    compensated: list[str] = field(default_factory=list)    # compensations that succeeded, in run order
    irreversible: list[str] = field(default_factory=list)   # steps that stay done
    manual: list[str] = field(default_factory=list)         # actions a human must handle


MAX_TRIES = 3


def run_saga(saga_id: str, steps: list[StepSpec], journal: History, service) -> SagaResult:
    """Run the steps in order. `service` is fixtures/services.ActionService.

    Unknown outcome ("timeout"): query by key first. committed -> ok; failed ->
    failed; absent -> execute the same key again, MAX_TRIES executes in total;
    unavailable or out of tries -> stop with state "manual_recovery",
    manual=[that action], and compensate NOTHING.

    All steps ok -> "completed". A failed step -> journal "compensation_pending", then
    for the earlier successful steps in reverse order run the compensation or the
    correction. A failing one goes to `manual` and the rest still run. A step with a
    correction is listed in `irreversible`. Final state:
      "compensated"             manual is empty
      "partially_compensated"   manual is not empty, some compensation succeeded
      "compensation_failed"     manual is not empty, no compensation succeeded
    (`compensated` never holds corrections.) An unknown compensation is resolved the
    same way; if it cannot be, it goes to `manual`.

    Re-running on the same journal after a crash must give the same result and must
    not repeat any effect.
    """
    raise NotImplementedError("HINT: record intent, then act; resolve unknowns before undoing")
