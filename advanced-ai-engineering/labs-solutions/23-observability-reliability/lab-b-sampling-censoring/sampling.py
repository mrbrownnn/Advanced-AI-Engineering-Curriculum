"""Head sampling, tail sampling with a finite buffer, and what can still be estimated."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TailPolicy:
    p_success: float = 0.01     # keep probability when no error is visible
    p_error: float = 1.0        # keep probability when an error is visible
    decision_wait: float = 10.0 # s from arrival to decision
    buffer_size: int = 100_000  # max traces waiting for a decision


@dataclass
class TailResult:
    failed_seen: np.ndarray     # bool per EXPORTED trace: error visible at decision time
    inclusion_p: np.ndarray     # per EXPORTED trace: the probability actually applied
    decided: int                # traces that reached a decision (kept or not)
    evicted: int                # traces pushed out of the buffer before their decision
    late_errors: int            # error spans that arrived after their trace's decision


@dataclass(frozen=True)
class Estimate:
    naive: float                # failed share of exported traces
    adjusted: float             # inverse-probability weighted share of exported traces
    identified: bool            # True only if nothing is missing for unknown reasons
    lower: float                # bounds on the failure rate over OFFERED requests
    upper: float


def visibility(p: float, k: int) -> float:
    """P(at least one of k independent events is sampled), each with probability p."""
    return 1.0 - (1.0 - p) ** k


def zero_window_fraction(p: float, k: int, windows: int, seed: int = 0) -> float:
    """Simulate `windows` windows with k rare events each, head sampled at p.

    Return the fraction of windows in which no rare event was sampled.
    """
    kept = np.random.default_rng(seed).binomial(k, p, size=windows)
    return float(np.mean(kept == 0))


def naive_rate(failed_seen) -> float:
    """Share of exported traces that are failures. 0.0 if nothing was exported."""
    y = np.asarray(failed_seen, float)
    return float(y.mean()) if y.size else 0.0


def weighted_rate(failed_seen, inclusion_p) -> float:
    """sum(y_i / p_i) / sum(1 / p_i). 0.0 if nothing was exported.

    Raise ValueError if any p_i is not in (0, 1].
    """
    y, p = np.asarray(failed_seen, float), np.asarray(inclusion_p, float)
    if np.any((p <= 0) | (p > 1)):
        raise ValueError("inclusion probability must be in (0, 1]")
    if not y.size:
        return 0.0
    return float(np.sum(y / p) / np.sum(1.0 / p))


def tail_sample(window, policy: TailPolicy, seed: int = 0) -> TailResult:
    """Replay one window through a tail sampler. Process requests in arrival order.

    - A crashed request never ends a span: it never enters the buffer and is not counted.
    - Before admitting a trace that arrives at time t, decide every waiting trace whose
      decision time (arrival + decision_wait) is <= t.
    - If the buffer already holds buffer_size traces, evict the OLDEST one (count it).
    - After the last arrival, decide everything still waiting.
    - At a decision, the error is visible only if the trace failed AND
      arrival + duration <= decision time. Visible: p = p_error, else p = p_success.
      Keep with probability p (draw from the seeded generator).
    - A failed trace whose duration exceeds decision_wait produces a late error: count it,
      whether or not the trace was kept. Evicted traces are not counted as late.
    """
    rng = np.random.default_rng(seed)
    waiting: deque = deque()
    seen, probs = [], []
    counts = {"decided": 0, "evicted": 0, "late": 0}

    def decide():
        i = waiting.popleft()
        visible = bool(window.failed[i]) and window.duration[i] <= policy.decision_wait
        counts["late"] += bool(window.failed[i]) and not visible
        counts["decided"] += 1
        p = policy.p_error if visible else policy.p_success
        if rng.random() < p:
            seen.append(visible)
            probs.append(p)

    for i in range(len(window.arrival)):
        if window.crashed[i]:
            continue
        while waiting and window.arrival[waiting[0]] + policy.decision_wait <= window.arrival[i]:
            decide()
        if len(waiting) >= policy.buffer_size:
            waiting.popleft()
            counts["evicted"] += 1
        waiting.append(i)
    while waiting:
        decide()
    return TailResult(np.array(seen, bool), np.array(probs, float),
                      counts["decided"], counts["evicted"], counts["late"])


def ingress_gap(offered: int, result: TailResult) -> int:
    """Requests in the ingress ledger that never reached a sampling decision."""
    return offered - result.decided


def estimate(result: TailResult, offered: int) -> Estimate:
    """Combine the exported traces with the ingress count.

    identified is True only when the ingress gap is 0 and there are no late errors.

    Bounds: let D = decided, r = adjusted. The observed part is taken to contain r * D
    failures (a sampling estimate, so the bounds carry its noise).
      lower = r * D / offered                       (every missing item was a success)
      upper = (r * D + gap + late_errors) / offered (every one was a failure)
    Clip upper to 1. When identified, lower == upper == adjusted.
    """
    r = weighted_rate(result.failed_seen, result.inclusion_p)
    gap = ingress_gap(offered, result)
    identified = gap == 0 and result.late_errors == 0
    lower = r * result.decided / offered
    upper = min(1.0, (r * result.decided + gap + result.late_errors) / offered)
    return Estimate(naive_rate(result.failed_seen), r, identified, lower, upper)
