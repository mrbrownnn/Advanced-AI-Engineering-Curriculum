"""Lab A experiment 2: acknowledgement vs visibility, per replica and through the cache.

Part 1 replays the Lesson 10.2 ledger. Part 2 draws many synthetic updates with random stage
times and probes three paths at the same instants: R1, R2, and the cache in front of R2.
    python experiments/run_freshness.py
"""
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_cache import SnapshotCache  # noqa: E402
from substrate import Replica  # noqa: E402
from visibility import stale_fraction, visibility_split  # noqa: E402

N, SEED, WINDOW_S = 500, 11, 120


def pct(xs, q):
    """Nearest-rank percentile."""
    xs = sorted(xs)
    return xs[max(0, -(-q * len(xs) // 100) - 1)]


ledger = {"R1": visibility_split(0.0, 11.0, 12.5), "R2": visibility_split(0.0, 11.0, 19.0),
          "stale_fraction_0_30s": stale_fraction([(float(t), ("R1", "R2")[t % 2]) for t in range(31)],
                                                 {"R1": 12.5, "R2": 19.0})}
print("Lesson 10.2 ledger:", ledger)

rng, rows = random.Random(SEED), []
for i in range(N):
    t_write = rng.uniform(3, 15)
    vis = {"R1": t_write + rng.expovariate(1 / 1.5), "R2": t_write + rng.expovariate(1 / 6.0)}
    if rng.random() < 0.05:                       # injected branch failure: R2 applies on a late retry
        vis["R2"] += 30.0
    r1, r2 = (Replica(n, [(0.0, 7), (vis[n], 8)]) for n in ("R1", "R2"))
    cache, stale, mislabelled = SnapshotCache(60.0), {"R1": 0, "R2": 0, "cache": 0}, 0
    first_fresh = None
    for t in range(WINDOW_S):
        need = 8 if t >= t_write else 7           # readers ask for v8 once the write is acknowledged
        served = cache.get("t1", "q", need, r2, float(t))
        fresh = {"R1": r1.read(t) == 8, "R2": r2.read(t) == 8, "cache": served.version == 8}
        for k, ok in fresh.items():
            stale[k] += not ok
        mislabelled += served.complete and served.version < need
        if fresh["cache"] and first_fresh is None:
            first_fresh = float(t)
    rows.append({"event": i, "ack_s": t_write, "R1_s": vis["R1"], "R2_s": vis["R2"],
                 "cache_first_fresh_s": first_fresh, "stale_probes": stale, "mislabelled": mislabelled})

fill = [r["cache_first_fresh_s"] if r["cache_first_fresh_s"] is not None else float("inf") for r in rows]
summary = {
    "lag_s": {k: {"p50": round(pct(v, 50), 1), "p95": round(pct(v, 95), 1)} for k, v in
              {"ack": [r["ack_s"] for r in rows], "R1": [r["R1_s"] for r in rows],
               "R2": [r["R2_s"] for r in rows], "cache": fill}.items()},
    "stale_fraction_0_120s": {k: round(sum(r["stale_probes"][k] for r in rows) / (N * WINDOW_S), 4)
                              for k in ("R1", "R2", "cache")},
    "ack_before_R2_visible": sum(r["ack_s"] < r["R2_s"] for r in rows),
    "answers_labelled_complete_but_old": sum(r["mislabelled"] for r in rows),
    "events": N,
}
for k, v in summary.items():
    print(k, v)
path = labkit.write_run(LAB, "freshness", rows, {
    "question": "How far does worker acknowledgement precede visibility on each read path?",
    "workload": {"events": N, "seed": SEED, "probe_interval_s": 1, "window_s": WINDOW_S},
    "aggregated_metrics": {"lesson_ledger": ledger, **summary},
    "known_limitations": ["synthetic stage times; the 5% branch failure rate is an input",
                          "stale fraction depends on the probe window"],
})
print(f"wrote {len(rows)} rows to {path}")
