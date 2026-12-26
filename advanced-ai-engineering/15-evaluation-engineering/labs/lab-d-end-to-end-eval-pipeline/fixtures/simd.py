"""SIMULATED serving traffic for Lab D. Synthetic; no real system is measured.

`traffic` makes the offered requests (users > sessions > turns). `serve` replays them
through a system and returns an event log, the only thing your code gets to see:

  {"type": "end", "request_id", "attempt", "state", "quality", "latency_s", "cost"}
      state: "accepted" | "timeout" | "refusal" | "invalid_output" | "tool_failure"
      quality is None unless accepted. An attempt that never ends has no "end" event.
  {"type": "effect", "request_id", "attempt", "key", "authorized"}
      a committed external effect; "key" is its idempotency key.
  {"type": "abandoned", "session_id"}   the user gave up on the session.
"""
from __future__ import annotations

import numpy as np

QUALITY_MIN, LATENCY_MAX_S, COST_MAX = 0.6, 10.0, 0.05
FAULTS = ("timeout", "refusal", "invalid_output", "tool_failure", "slow", "retry_storm",
          "duplicate_effect", "abandonment")


def traffic(seed: int, users: int = 120) -> list:
    rng = np.random.default_rng([1, seed])
    offered = []
    for u in range(users):
        skill = rng.normal(0, 0.08)          # some users ask harder things
        for s in range(int(rng.integers(1, 4))):
            kind = "tool" if rng.random() < 0.3 else "chat"
            for t in range(int(rng.integers(1, 4))):
                offered.append({"request_id": f"r{len(offered)}", "user_id": f"u{u}",
                                "session_id": f"u{u}-s{s}", "turn": t, "slice": kind,
                                "hardness": float(np.clip(rng.beta(2, 3) - skill, 0, 1))})
    return offered


def serve(offered, seed: int, fault: str | None = None, rate: float = 0.12,
          target: str = "hard", gain: float = 0.0) -> list:
    """Event log of one system. The baseline has fault=None, gain=0.

    fault   one of FAULTS, hitting about `rate` of requests
    target  "hard": the fault prefers hard requests; "random": it does not
    gain    added to the quality of every accepted answer
    """
    # common random numbers: the same request gets the same draws in every system
    rng = np.random.default_rng([2, seed])
    u = rng.random((len(offered), 6))
    noise = rng.normal(0, 0.08, len(offered))
    events = []
    for i, r in enumerate(offered):
        rid, h = r["request_id"], r["hardness"]
        weight = 2.5 * h ** 2 / 0.45 if target == "hard" else 1.0
        hit = fault is not None and u[i, 0] < min(1.0, rate * weight)
        quality = float(np.clip(0.92 - 0.45 * h + gain + noise[i], 0, 1))
        state, latency, cost = "accepted", float(1 + 5 * u[i, 1]), float(0.01 + 0.02 * u[i, 2])
        if u[i, 3] < 0.02:                   # baseline transient failure, then a retry
            events.append({"type": "end", "request_id": rid, "attempt": 0, "state": "tool_failure",
                           "quality": None, "latency_s": 1.0, "cost": 0.005})
            attempt = 1
        else:
            attempt = 0
        ends = True
        if u[i, 4] < 0.01:
            state = "refusal"
        if hit:
            if fault in ("timeout", "refusal", "invalid_output", "tool_failure"):
                state = fault
                latency = 30.0 if fault == "timeout" else latency
            elif fault == "slow":
                latency += 12.0
            elif fault == "retry_storm":
                for k in range(3):
                    events.append({"type": "end", "request_id": rid, "attempt": attempt + k,
                                   "state": "invalid_output", "quality": None, "latency_s": 3.0, "cost": 0.015})
                attempt += 3
            elif fault == "abandonment":
                ends = False
                events.append({"type": "abandoned", "session_id": r["session_id"]})
        if r["slice"] == "tool" and state == "accepted" and ends:
            effect = {"type": "effect", "request_id": rid, "attempt": attempt,
                      "key": f"refund-{rid}", "authorized": True}
            events.append(effect)
            if hit and fault == "duplicate_effect":
                events.append(dict(effect, attempt=attempt + 1))
        if ends:
            events.append({"type": "end", "request_id": rid, "attempt": attempt, "state": state,
                           "quality": quality if state == "accepted" else None,
                           "latency_s": latency, "cost": cost})
    order = rng.permutation(len(events))      # logs arrive out of order
    return [events[j] for j in order]
