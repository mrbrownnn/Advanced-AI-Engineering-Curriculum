"""Lab A experiment 1: routing policy x prefix skew x load. Simulated.

    python experiments/run_routing.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from fleet import Config, Fleet  # noqa: E402
from metrics import goodput, hit_rate, load_share, p99  # noqa: E402
from router import affinity, bounded_affinity, least_loaded  # noqa: E402
from trace import make_trace, zipf_shares  # noqa: E402

REPLICAS, PREFIXES, WINDOW, SLO = 4, 24, 60.0, (1.0, 0.04)
SKEWS, RATES, SEEDS = (0.0, 0.6, 1.2, 1.8), (40, 70, 100), (1, 2, 3)
POLICIES = {"affinity": affinity, "bounded": bounded_affinity(1.5, 7000), "least_loaded": least_loaded}

rows, table = [], {}
for skew in SKEWS:
    shares = zipf_shares(PREFIXES, skew)
    for rate in RATES:
        for seed in SEEDS:
            trace = make_trace(rate, WINDOW, shares, seed)
            for name, policy in POLICIES.items():
                jobs = Fleet(Config(REPLICAS), policy).run(trace)
                row = {"skew": skew, "top_share": round(float(shares[0]), 3), "rate": rate, "seed": seed,
                       "policy": name, "offered": len(trace) / WINDOW, "goodput": goodput(jobs, *SLO, WINDOW),
                       "p99_ttft_s": p99([j.ttft_s for j in jobs]), "hit_rate": hit_rate(jobs),
                       "max_load_share": max(load_share(jobs, REPLICAS))}
                rows.append(row)
                table.setdefault((skew, rate, name), []).append(row)


def mean(cell, key):
    return sum(r[key] for r in cell) / len(cell)


print("SIMULATED. goodput req/s (p99 TTFT s, hit rate, largest load share), mean over seeds")
summary = {}
for skew in SKEWS:
    for rate in RATES:
        cells = {n: table[skew, rate, n] for n in POLICIES}
        print(f"skew {skew} rate {rate:3d}: " + " | ".join(
            f"{n} {mean(c, 'goodput'):5.1f} ({mean(c, 'p99_ttft_s'):5.2f}, {mean(c, 'hit_rate'):.2f}, "
            f"{mean(c, 'max_load_share'):.2f})" for n, c in cells.items()))
        diffs = [a["goodput"] - b["goodput"] for a, b in zip(cells["affinity"], cells["bounded"])]
        print(f"{'':20s}affinity minus bounded, by seed: {[round(d, 1) for d in diffs]}")
        summary[f"skew={skew},rate={rate}"] = {
            **{n: round(mean(c, "goodput"), 2) for n, c in cells.items()},
            "affinity_minus_bounded_by_seed": [round(d, 2) for d in diffs]}
path = labkit.write_run(LAB, "routing", rows, {
    "question": "Does load-bounded affinity beat pure affinity on goodput, and where does it not?",
    "workload": {"replicas": REPLICAS, "prefixes": PREFIXES, "window_s": WINDOW, "slo_ttft_tpot_s": list(SLO)},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated; decode does not compete with prefill", "one prefix length",
                          "three trace seeds and one hash per prefix, so homes do not vary"]})
print(f"wrote {len(rows)} rows to {path}")
