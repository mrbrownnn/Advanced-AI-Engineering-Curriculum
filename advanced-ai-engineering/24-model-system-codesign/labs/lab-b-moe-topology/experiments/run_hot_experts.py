"""Lab B experiment 2 (BREAK): raise the expert skew, then add copies of hot experts. SIMULATED.

    python experiments/run_hot_experts.py
"""
import numpy as np

import simulate as S
from bugged_rebalance import rebalance
from simulate import C, labkit

TOKENS, SLOTS = 32, 5       # 4 slots hold one copy of each expert, so 1 slot per GPU is redundant
cl = C.Cluster(inter_bytes_per_s=80e9)
rows, summary = [], {}
for skew in (0.0, 0.4, 0.8, 1.2, 1.6):
    for limit in (8, 2):
        plain = [S.route(cl, TOKENS, skew, limit, layer, C.plain_placement(cl)) for layer in S.LAYERS]
        # Plan on batch 0, measure on batch 1.
        plans = [rebalance(np.bincount(r[2].ravel(), minlength=C.EXPERTS), cl.devices, SLOTS) for r in plain]
        cases = {"plain": [S.route(cl, TOKENS, skew, limit, layer, C.plain_placement(cl), 1) for layer in S.LAYERS],
                 "redundant": [S.route(cl, TOKENS, skew, limit, layer, p.placement, 1)
                               for layer, p in zip(S.LAYERS, plans)]}
        for case, routed in cases.items():
            row = {"skew": skew, "limit": limit, "case": case,
                   **S.summarize(cl, TOKENS, [S.measure(cl, TOKENS, r) for r in routed], False)}
            if case == "redundant":
                row["planned_gamma"] = float(np.mean([p.expected_gamma for p in plans]))
            rows.append(row)
            summary[f"skew={skew} M={limit} {case}"] = row
            print(f"skew={skew} M={limit} {case:9s}", {k: round(v, 2) if isinstance(v, float) else v
                                                       for k, v in row.items() if k not in ("skew", "limit", "case")})
path = labkit.write_run(S.LAB, "hot-experts", rows, {
    "question": "Is node-limited routing sufficient when one expert is hot, and do redundant copies repair it?",
    "workload": {"cluster": str(cl), "tokens_per_gpu": TOKENS, "slots_per_gpu": SLOTS},
    "aggregated_metrics": summary,
    "known_limitations": ["SIMULATED: assumed device numbers", "popularity is stationary between planning and use"]})
print(f"wrote {len(rows)} rows to {path}")
