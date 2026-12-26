"""One-second-step replay of a replicated server with delayed scaling. Provided plumbing.

SIMULATION. No GPU, no model, no Kubernetes. Each ready pod has SLOTS slots and each
request holds one slot for SERVICE_S seconds, so a pod serves SLOTS / SERVICE_S req/s.
That service curve is the same in every variant.

Each second t:  1) pods whose startup ended become ready;  2) running requests finish;
3) arrivals join the queue, or are rejected if it is full;  4) waiting requests past their
patience leave;  5) ready, non-retiring pods take waiting requests (FIFO);  6) every SYNC_S
seconds (after WARMUP_S) the controller sees samples that are metric_delay_s old;
7) its decision is applied actuation_s later.

A sample is a list with one entry per pod that existed when it was taken: the pod's load
(running requests + its share of the queue), or None for a pod that is still loading or
whose scrape was lost.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SLOTS, SERVICE_S, SYNC_S = 4, 4, 5
WARMUP_S = 60        # the controller starts once the initially empty system has filled


@dataclass(frozen=True)
class Scenario:
    duration_s: int = 600
    base_rate: float = 3.0        # req/s
    burst_rate: float = 8.0
    burst_start: int = 200
    burst_len: int = 180
    initial_pods: int = 4
    min_pods: int = 2
    max_pods: int = 12
    metric_delay_s: int = 15      # age of the samples the controller sees
    actuation_s: int = 15         # decision to pod creation
    startup_s: int = 45           # pod creation to engine-ready
    missing_prob: float = 0.0     # a ready pod's sample is lost
    queue_limit: int = 300
    patience_s: int = 60          # waiting longer than this: timeout
    impatient_share: float = 0.05 # these users cancel after 10 s
    slo_wait_s: int = 5           # served but waited longer: an SLO miss


def arrivals(s: Scenario, seed: int = 0) -> list:
    """Per second, a list of patience values (one per arriving request)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(s.duration_s):
        rate = s.burst_rate if s.burst_start <= t < s.burst_start + s.burst_len else s.base_rate
        n = int(rng.poisson(rate))
        out.append([10 if u < s.impatient_share else s.patience_s for u in rng.random(n)])
    return out


def simulate(s: Scenario, controller, seed: int = 0) -> dict:
    """controller.decide(t, sample) -> desired pod count.

    Returns {"counts": {...request outcomes...}, "timeline": [one row per second]}.
    Timeline keys: t, desired, current, ready, useful, queue, oldest_wait, sample_age.
    Counts keys: offered, on_time, late, rejected, timeout, cancelled, unfinished.
    """
    rng = np.random.default_rng([seed, 1])
    traffic = arrivals(s, seed)
    pods = [{"ready_at": 0, "running": [], "retiring": False} for _ in range(s.initial_pods)]
    queue: deque = deque()                       # (arrival_t, patience)
    c = dict.fromkeys(("offered", "on_time", "late", "rejected", "timeout", "cancelled"), 0)
    history, pending, timeline = [], [], []
    desired = s.initial_pods
    for t in range(s.duration_s):
        for p in pods:
            p["running"] = [(end, w) for end, w in p["running"] if end > t or _done(c, w, s)]
        pods = [p for p in pods if not (p["retiring"] and not p["running"])]
        for patience in traffic[t]:
            c["offered"] += 1
            if len(queue) >= s.queue_limit:
                c["rejected"] += 1
            else:
                queue.append((t, patience))
        kept = deque()
        for at, patience in queue:
            if t - at >= patience:
                c["cancelled" if patience < s.patience_s else "timeout"] += 1
            else:
                kept.append((at, patience))
        queue = kept
        ready = [p for p in pods if p["ready_at"] <= t and not p["retiring"]]
        for p in sorted(ready, key=lambda p: len(p["running"])):
            while queue and len(p["running"]) < SLOTS:
                at, _ = queue.popleft()
                p["running"].append((t + SERVICE_S, t - at))
        share = len(queue) / len(ready) if ready else 0.0
        history.append([None if p["ready_at"] > t or rng.random() < s.missing_prob
                        else len(p["running"]) + share for p in pods if not p["retiring"]])
        age = None
        if t % SYNC_S == 0 and t >= max(s.metric_delay_s, WARMUP_S):
            age = s.metric_delay_s
            want = controller.decide(t, history[t - s.metric_delay_s])
            pending.append((t + s.actuation_s, min(s.max_pods, max(s.min_pods, int(want)))))
        while pending and pending[0][0] <= t:
            desired = pending.pop(0)[1]
            _resize(pods, desired, t, s.startup_s)
        live = [p for p in pods if not p["retiring"]]
        timeline.append({"t": t, "desired": desired, "current": len(live),
                         "ready": sum(p["ready_at"] <= t for p in live),
                         "useful": sum(bool(p["running"]) for p in live),
                         "queue": len(queue), "oldest_wait": t - queue[0][0] if queue else 0,
                         "sample_age": age})
    c["unfinished"] = len(queue)
    for p in pods:
        for _, waited in p["running"]:
            c["unfinished"] += 1
    return {"counts": c, "timeline": timeline}


def needed_pods(rate: float) -> int:
    return math.ceil(rate * SERVICE_S / SLOTS)


def _done(c, waited, s) -> bool:
    c["late" if waited > s.slo_wait_s else "on_time"] += 1
    return False


def _resize(pods, desired, t, startup_s):
    live = [p for p in pods if not p["retiring"]]
    for _ in range(desired - len(live)):
        pods.append({"ready_at": t + startup_s, "running": [], "retiring": False})
    excess = len(live) - desired
    if excess > 0:   # remove loading pods first (newest first), then the least busy
        order = sorted(live, key=lambda p: (p["ready_at"] <= t, len(p["running"]), -p["ready_at"]))
        for p in order[:excess]:
            p["retiring"] = True
