"""Compare batching policies per arrival regime on the SIMULATED server.

    python experiments/run_batching.py
Commit report.md sections 1-2 first. Thresholds and regimes come from fixtures/rules.json;
change them only before you run.
"""
import json
import pathlib
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import sim  # noqa: E402
from batching import verdict  # noqa: E402

rules = json.loads((LAB / "fixtures" / "rules.json").read_text())
scenarios = [(name, rate, {}) for name, rate in rules["regimes_rps"].items()]
scenarios.append(("one-10-image-mix", 4.0, {"mix": (0.99, 0.0, 0.01), "multi_images": 10}))
rows, summary = [], []
for regime, rate, kw in scenarios:
    for kernel in ("dense", "masked"):
        results = {}
        for policy in ("global", "modality", "modality_length"):
            per_seed = []
            for seed in rules["seeds"]:
                trace = sim.make_trace(rules["n_requests"], rate, seed, **kw)
                s = sim.summarize(sim.run(trace, policy, kernel=kernel))
                per_seed.append(s)
                rows.append({"regime": regime, "kernel": kernel, "policy": policy, "seed": seed, **s})
            results[policy] = per_seed
        for policy, per_seed in results.items():
            med = {k: round(statistics.median(s[k] for s in per_seed), 3) for k in per_seed[0]}
            cell = {"regime": regime, "kernel": kernel, "policy": policy, **med}
            if policy != "global":
                wins = [verdict(b, c, rules) for b, c in zip(results["global"], per_seed)]
                cell["supported_seeds"] = sum(w["supported"] for w in wins)
                cell["failed"] = sorted({f for w in wins for f in w["failed"]})
            summary.append(cell)
            print(regime, kernel, policy, {k: cell.get(k) for k in
                  ("eta_positions", "throughput_rps", "ttft_p50_ms", "ttft_p99_ms", "supported_seeds", "failed")})

path = labkit.write_run(LAB, "batching", rows, {
    "question": "CLM-017: does shape bucketing help, per arrival regime and kernel assumption?",
    "workload": {"rules": rules, "batch": sim.BATCH},
    "aggregated_metrics": {"median_over_seeds": summary},
    "known_limitations": ["SIMULATED cost model; padded tiles assumed encoded in the dense kernel"],
})
print(f"wrote {len(rows)} rows to {path}")
