"""Lab A, part 2: defect x layer detection matrix, with false passes and false fails.

    python experiments/run_gate_matrix.py [seeds]
"""
import pathlib
import sys
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import gates as G  # noqa: E402
from world import COUNTRIES, DEFECTS, NOW, REVENUE_SHARE, WINDOW, clean_batch, defective_batch  # noqa: E402

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TOLERANCES = (0.05, 0.10, 0.15, 0.20)
LAYERS = {
    "schema": lambda b: G.check_schema(b, COUNTRIES),
    "relational": G.check_relational,
    "semantic": lambda b: G.check_semantic(b, WINDOW),
    "policy": lambda b: G.check_policy(b, NOW),
    **{f"canary@{t}": (lambda b, t=t: G.consumer_canary(b, REVENUE_SHARE, t)) for t in TOLERANCES},
}
rows, table = [], {}
for kind in ["clean", *DEFECTS]:
    hits = Counter()
    for seed in range(SEEDS):
        b = clean_batch(seed) if kind == "clean" else defective_batch(kind, seed)
        fired = {name: [a.reason for a in check(b)] for name, check in LAYERS.items()}
        rows.append({"kind": kind, "seed": seed, "fired": {k: v for k, v in fired.items() if v}})
        hits.update(k for k, v in fired.items() if v)
        four = any(fired[k] for k in ("schema", "relational", "semantic", "policy"))
        hits["four layers"] += four
    table[kind] = {k: round(hits[k] / SEEDS, 3) for k in [*LAYERS, "four layers"]}

cols = [*LAYERS, "four layers"]
print("share of batches flagged (first row = false fails, other rows = detections)")
print(f"{'':17s}" + "".join(f"{c:>12s}" for c in cols))
for kind, r in table.items():
    print(f"{kind:17s}" + "".join(f"{r[c]:12.2f}" for c in cols))

path = labkit.write_run(LAB, "gate-matrix", rows, {
    "question": "Which planted defects does each layer catch, and what does the canary cost in false fails?",
    "workload": {"configuration": f"{SEEDS} seeds, 200 orders, 60 users per batch"},
    "aggregated_metrics": {"flag_rate": table},
    "known_limitations": ["synthetic batches; defect rates and sizes are planted", "one defect per batch"],
})
print(f"wrote {path}")
