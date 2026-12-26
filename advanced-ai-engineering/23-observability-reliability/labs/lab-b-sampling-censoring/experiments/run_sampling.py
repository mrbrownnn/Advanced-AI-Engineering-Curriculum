"""Lab B experiment: head visibility, then tail sampling under five loss mechanisms.

    python experiments/run_sampling.py
    LAB_IMPL=solution python experiments/run_sampling.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

from sampling import TailPolicy, estimate, ingress_gap, tail_sample, visibility, zero_window_fraction  # noqa: E402
from traffic import make_window  # noqa: E402

WINDOWS, N = 30, 10_000
burst = {"burst_factor": 5.0}
CASES = {
    "clean": ({}, {}),
    "evict_burst_same_failure_rate": (burst, {"buffer_size": 1500}),
    "evict_burst_with_failures": ({**burst, "burst_fail_prob": 0.04}, {"buffer_size": 1500}),
    "burst_with_failures_no_eviction": ({**burst, "burst_fail_prob": 0.04}, {}),
    "late_spans_wait_3s": ({}, {"decision_wait": 3.0}),
    "crash_0.2pct": ({"crash_rate": 0.002}, {}),
}

rows, summary = [], {}
zero = zero_window_fraction(0.01, 40, 1000, seed=0)
summary["head"] = {"predicted_zero_fraction": 1 - visibility(0.01, 40), "observed_1000_windows": zero,
                   "monte_carlo_se": float((0.669 * 0.331 / 1000) ** 0.5)}
print(summary["head"])
for name, (traffic, policy) in CASES.items():
    cell = []
    for seed in range(WINDOWS):
        w = make_window(N, seed=seed, **traffic)
        r = tail_sample(w, TailPolicy(**policy), seed=seed)
        e = estimate(r, N)
        truth = float(w.failed.mean())
        cell.append({"case": name, "seed": seed, "truth": truth, "naive": e.naive, "adjusted": e.adjusted,
                     "lower": e.lower, "upper": e.upper, "identified": e.identified, "evicted": r.evicted,
                     "late_errors": r.late_errors, "ingress_gap": ingress_gap(N, r)})
    rows += cell
    m = {k: float(np.mean([c[k] for c in cell])) for k in
         ("truth", "naive", "adjusted", "lower", "upper", "evicted", "late_errors", "ingress_gap")}
    bias = np.array([c["adjusted"] - c["truth"] for c in cell])
    m["adjusted_bias"] = float(bias.mean())
    m["adjusted_bias_se"] = float(bias.std(ddof=1) / len(bias) ** 0.5)
    if not all(c["identified"] for c in cell):
        m["truth_inside_bounds"] = float(np.mean([c["lower"] <= c["truth"] <= c["upper"] for c in cell]))
    summary[name] = m
    print(name, {k: round(v, 5) for k, v in m.items()})

path = labkit.write_run(LAB, "sampling", rows, {
    "question": "When does inverse-probability weighting recover the offered failure rate?",
    "workload": {"windows": WINDOWS, "requests_per_window": N},
    "aggregated_metrics": summary,
    "confidence": {"method": "standard error over independent windows", "confidence_level": None, "intervals": {}},
    "known_limitations": ["synthetic traffic", "one-process FIFO eviction, not a collector"],
})
print(f"wrote {path}")
