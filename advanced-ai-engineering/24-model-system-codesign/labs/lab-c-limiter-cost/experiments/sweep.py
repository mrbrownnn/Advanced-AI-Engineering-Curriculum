"""Helper for the Lab C experiments: open-loop rate sweeps on the simulated replica."""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import world as W  # noqa: E402
from engine import simulate  # noqa: E402
from goodput import attainment, goodput, observed_limiter, replica_goodput  # noqa: E402

WARMUP_S, END_S, STOP_S = 40.0, 240.0, 280.0      # arrivals in [WARMUP, END) count


def p(values, q):
    """Nearest-rank quantile, so unfinished requests stay infinite."""
    return float(np.quantile(values, q, method="higher")) if values else 0.0


def one_run(candidate, rate, seed, cap=W.SCHEDULER_CAP, budget=512, documents=0.3):
    requests = W.mixed_stream(rate, STOP_S, seed, documents)
    records, tel = simulate(candidate, requests, cap, budget, WARMUP_S, STOP_S)
    window = [r for r in records if WARMUP_S <= r.arrival_s < END_S]
    met = attainment(records, W.SLOS, WARMUP_S, END_S)
    tpot = p([r.tpot_s for r in window], 0.95)
    return {"candidate": candidate.name, "rate": rate, "seed": seed,
            "goodput": goodput(records, W.SLOS, WARMUP_S, END_S), "attainment": met,
            **{f"{k}_p{q}_{m}_ms": 1e3 * p([getattr(r, m + "_s") for r in window if r.kind == k], q / 100)
               for k in W.SLOS for q in (95, 99) for m in ("ttft", "tpot")},
            "limiter": observed_limiter(tel, tpot, W.SLOS["chat"]["tpot_s"]), **vars(tel)}


def capacity(candidate, seed, step=0.5, start=0.0, **settings):
    """Raise the rate until two rates in a row miss the target. Returns (goodput, rows).

    `start` skips rates that are known to be far below capacity."""
    rows, misses, rate = [], 0, max(step, step * round(start / step))
    while misses < 2:
        rows.append(one_run(candidate, rate, seed, **settings))
        misses = 0 if min(rows[-1]["attainment"].values()) >= 0.95 else misses + 1
        rate += step
    return replica_goodput({r["rate"]: (r["goodput"], r["attainment"]) for r in rows}), rows
