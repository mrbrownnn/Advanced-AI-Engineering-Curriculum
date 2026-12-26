"""Lab A experiment 2: is a workload generator matched across seeds?

    python experiments/run_matching.py
"""
import pathlib
import sys
from itertools import combinations

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from gate import contract_hash  # noqa: E402
from workload import iid_workload, length_gaps, matched_workload  # noqa: E402
from world import GATE, LENGTH_TOLERANCE, WORKLOAD  # noqa: E402

rows, summary = [], {}
for name, make in (("iid", iid_workload), ("matched", matched_workload)):
    for n in (100, 400, 1600, 6400):
        runs = [make(WORKLOAD, n, seed) for seed in range(8)]
        worst = []
        for (i, a), (j, b) in combinations(enumerate(runs), 2):
            gaps = length_gaps(a, b)
            worst.append(max(gaps.values()))
            rows.append({"generator": name, "n": n, "seeds": [i, j], **gaps, "worst": worst[-1]})
        tokens = [sum(r.prompt_tokens + r.output_tokens for r in w) / n for w in runs]
        summary[f"{name}, n={n}"] = {
            "pairs_inside_tolerance": sum(w <= LENGTH_TOLERANCE for w in worst) / len(worst), "worst_gap": max(worst),
            "mean_tokens_per_request_min_max": [min(tokens), max(tokens)]}
        print(f"{name:8s} n={n:5d}: {summary[f'{name}, n={n}']}")
path = labkit.write_run(LAB, "matching", rows, {
    "question": "Do two seeds give the same length distributions within the declared tolerance?",
    "workload": {"contract": WORKLOAD, "contract_sha256": contract_hash(WORKLOAD),
                 "gate_sha256": contract_hash(GATE), "tolerance": LENGTH_TOLERANCE},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic lognormal lengths; check your own trace for prefix structure and tenant mix"]})
print(f"wrote {len(rows)} rows to {path}")
