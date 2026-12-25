"""Seeded synthetic product: exposures, hidden satisfaction, self-selected feedback.

Every number produced here is SYNTHETIC. It is not a measurement of any real system.
This file is plumbing. You do not need to change it.

Model, per exposure:
  stratum            observed task type ("code", "billing", "creative")
  satisfied          hidden truth, Bernoulli(s[stratum])
  severe             hidden; half of the unsatisfied answers are egregious
  volunteered thumb  P(up | satisfied) = r_up * prominence
                     P(down | unsatisfied) = r_down * prominence * (1 + gamma if severe else 1 - gamma)
  prompted arm       a random `prompt_fraction` of exposures is asked "did this help?"
                     P(answer) = a = prompt_answer. With gamma > 0, severe answers reply
                     with a + gamma*min(a, 1-a) and mild bad ones with a - gamma*min(a, 1-a).
  regenerate         tracks satisfaction in "code" and "billing"; pure exploration in "creative"
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATA = ("code", "billing", "creative")


@dataclass(frozen=True)
class Config:
    weight: tuple = (0.40, 0.35, 0.25)
    s: tuple = (0.80, 0.60, 0.70)
    r_up: tuple = (0.06, 0.04, 0.08)
    r_down: tuple = (0.15, 0.25, 0.10)
    prominence: float = 1.0
    prompt_fraction: float = 0.20
    prompt_answer: float = 0.60
    gamma: float = 0.0
    regen_sat: tuple = (0.03, 0.04, 0.15)
    regen_unsat: tuple = (0.20, 0.22, 0.15)
    mean_delay_h: float = 6.0

    def true_share(self) -> float:
        return float(np.dot(self.weight, self.s))


@dataclass(frozen=True)
class Counts:
    """Sufficient statistics of one stratum in one window.

    `up` and `down` count volunteered thumbs over ALL exposures. The four `arm_*`
    fields count prompted exposures that ANSWERED, split by their answer and by
    whether the same exposure also volunteered a thumb.
    """
    exposures: int
    up: int
    down: int
    arm_sat_up: int
    arm_sat_quiet: int
    arm_unsat_down: int
    arm_unsat_quiet: int


@dataclass(frozen=True)
class Exposure:
    trace_id: str
    user_id: str
    stratum: str
    time_h: float


@dataclass(frozen=True)
class Event:
    trace_id: str
    kind: str           # "up", "down" or "regenerate"
    time_h: float       # when the user acted
    ingest_h: float     # when the row became readable (asynchronous ingestion)


def draw_counts(cfg: Config, n: int, rng: np.random.Generator) -> dict[str, Counts]:
    """One window of `n` exposures, summarised per stratum."""
    out = {}
    sizes = rng.multinomial(n, cfg.weight)
    a, g = cfg.prompt_answer, cfg.gamma
    half = min(a, 1 - a)
    for i, name in enumerate(STRATA):
        s, ru = cfg.s[i], cfg.r_up[i] * cfg.prominence
        rd = cfg.r_down[i] * cfg.prominence
        f = cfg.prompt_fraction
        sat_up, sat_quiet = s * ru, s * (1 - ru)
        unsat = [(0.5 * (1 - s), rd * (1 + g), a + g * half),
                 (0.5 * (1 - s), rd * (1 - g), a - g * half)]
        cells = [sat_up * f * a, sat_quiet * f * a,
                 sum(p * r * f * q for p, r, q in unsat),
                 sum(p * (1 - r) * f * q for p, r, q in unsat),
                 sat_up * (1 - f * a),
                 sum(p * r * (1 - f * q) for p, r, q in unsat)]
        cells.append(1.0 - sum(cells))
        c = rng.multinomial(sizes[i], cells)
        out[name] = Counts(int(sizes[i]), int(c[0] + c[4]), int(c[2] + c[5]),
                           int(c[0]), int(c[1]), int(c[2]), int(c[3]))
    return out


def draw_logs(cfg: Config, n: int, rng: np.random.Generator, window_h: float = 168.0):
    """(exposures, events, truth) for the ledger. `truth` maps trace_id -> satisfied.

    Events arrive out of order, some are delivered twice, and a few name a trace
    that is not in the exposure log.
    """
    exposures, events, truth = [], [], {}
    for k in range(n):
        i = int(rng.choice(len(STRATA), p=cfg.weight))
        tid, t = f"tr{k:06d}", float(rng.uniform(0, window_h))
        exposures.append(Exposure(tid, f"u{int(rng.integers(n // 4 + 1))}", STRATA[i], t))
        sat = bool(rng.random() < cfg.s[i])
        truth[tid] = sat
        severe = rng.random() < 0.5
        rd = cfg.r_down[i] * cfg.prominence * (1 + cfg.gamma if severe else 1 - cfg.gamma)
        acts = []
        if rng.random() < (cfg.r_up[i] * cfg.prominence if sat else rd):
            acts.append("up" if sat else "down")
        if rng.random() < (cfg.regen_sat[i] if sat else cfg.regen_unsat[i]):
            acts.append("regenerate")
        for kind in acts:
            when = t + float(rng.exponential(0.5))
            ev = Event(tid, kind, when, when + float(rng.exponential(cfg.mean_delay_h)))
            events.append(ev)
            if rng.random() < 0.05:
                events.append(Event(tid, kind, when, ev.ingest_h + 1.0))
    events += [Event(f"gone{k}", "down", 1.0, 2.0) for k in range(max(1, n // 200))]
    rng.shuffle(events)
    return exposures, events, truth
