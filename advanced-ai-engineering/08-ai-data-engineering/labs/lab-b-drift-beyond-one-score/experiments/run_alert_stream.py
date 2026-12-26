"""Lab B, part 2: tune alert rules on half a year, score them on the other half.

    python experiments/run_alert_stream.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import alerts as A  # noqa: E402
import signals as Sg  # noqa: E402
from world import make_stream, sample  # noqa: E402

DAYS, HALF, DELAY, LABELS, STREAMS = 360, 180, 7, 150, 20
HOURS, RATE, MISS_COSTS = 1.5, 80, (600, 3000)
REF = sample("concept", 0.0, 100_000, 7)
EDGES = Sg.quantile_edges(REF["x"], 10)
BASE, REF_ERR = Sg.bin_counts(REF["x"], EDGES), Sg.slice_errors(REF)["all"][1]
PSI_T, CAN_T = (0.03, 0.05, 0.08, 0.12, 0.2, 0.4), (0.02, 0.04, 0.06, 0.08, 0.12)
RULES = {"psi": [(t, None) for t in PSI_T], "canary": [(None, c) for c in CAN_T],
         "psi and canary": [(t, c) for t in PSI_T for c in CAN_T], "never alert": [(9e9, None)]}
harm_cache = {}


def harmful(f, m):
    if (f, m) not in harm_cache:
        harm_cache[f, m] = Sg.is_harmful(REF, sample(f, m, 100_000, 13))
    return harm_cache[f, m]


def signals_of(stream):
    """PSI is known the same day. The canary labels 150 rows per day; labels arrive 7 days late."""
    p = np.array([Sg.psi(Sg.bin_counts(b["x"], EDGES), BASE, 0.5) for b in stream["batches"]])
    drop = np.array([(b["y"][:LABELS] != b["yhat"][:LABELS]).mean() - REF_ERR for b in stream["batches"]])
    return p, drop


def flags(p, drop, rule):
    t, c = rule
    late = np.full(DAYS, -np.inf)
    late[DELAY:] = drop[:-DELAY]
    if c is None:
        return p > t
    if t is None:
        return late > c
    lp = np.full(DAYS, -np.inf)
    lp[DELAY:] = p[:-DELAY]
    return (lp > t) & (late > c)


def score(sig, incidents, rule, lo, hi, miss):
    f = flags(*sig, rule)
    days = A.open_alerts(list(f[lo:hi]), 7)
    inc = [(s - lo, e - lo) for s, e in incidents if lo <= s < hi]
    r = A.score_alerts(days, inc, grace=DELAY)
    return {**r, "total": A.alert_cost(r["alerts"], r["flagged"], r["incidents"], HOURS, RATE, miss)["total"]}


streams = []
for seed in range(STREAMS):
    st = make_stream(seed, DAYS)
    streams.append((signals_of(st), [(s, e) for s, e, f, m in st["episodes"] if harmful(f, m)]))

rows, summary = [], {}
for miss in MISS_COSTS:
    print(f"\nmiss cost {miss}: held-out half-year, mean over {STREAMS} streams")
    print(f"{'rule':15s} {'alerts':>7s} {'false':>6s} {'recall':>7s} {'delay':>6s} {'cost':>7s}  95% CI of cost minus psi")
    held = {}
    for name, grid in RULES.items():
        held[name] = []
        for i, (sig, inc) in enumerate(streams):
            best = min(grid, key=lambda r: score(sig, inc, r, 0, HALF, miss)["total"])
            out = score(sig, inc, best, HALF, DAYS, miss)
            held[name].append(out)
            rows.append({"miss_cost": miss, "rule": name, "stream": i, "threshold": [None if x is None else float(x) for x in best], **out})
    rng = np.random.default_rng(0)
    for name, outs in held.items():
        def mean(k):
            v = [o[k] for o in outs if o[k] is not None]
            return float(np.mean(v)) if v else float("nan")
        d = np.array([o["total"] - q["total"] for o, q in zip(outs, held["psi"])])
        ci = np.quantile(rng.choice(d, (2000, len(d))).mean(1), [0.025, 0.975])
        summary[f"{name},miss={miss}"] = {k: round(mean(k), 3) for k in ("alerts", "false_alerts", "recall", "mean_delay", "total")}
        print(f"{name:15s} {mean('alerts'):7.1f} {mean('false_alerts'):6.1f} {mean('recall'):7.2f} {mean('mean_delay'):6.1f}"
              f" {mean('total'):7.0f}  [{ci[0]:+.0f}, {ci[1]:+.0f}]")

path = labkit.write_run(LAB, "alert-stream", rows, {
    "question": "Which alert rule is cheapest on held-out windows, and does the ranking survive a change of miss cost?",
    "workload": {"configuration": f"{STREAMS} streams x {DAYS} days; tune on days 0-179, score on 180-359"},
    "aggregated_metrics": summary,
    "confidence": {"method": "bootstrap over streams, paired with the psi rule", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["planted episodes; one feature", "costs are exercise assumptions", "labels cost nothing here"],
})
print(f"wrote {path}")
