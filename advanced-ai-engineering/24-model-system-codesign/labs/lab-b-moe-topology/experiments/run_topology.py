"""Lab B experiment 1: bandwidth threshold, node limit, tokens per GPU, nodes, overlap. SIMULATED.

    python experiments/run_topology.py
"""
from dataclasses import replace

import simulate as S
from simulate import C, labkit
from traffic import threshold_bandwidth

BUDGET_MS, BANDWIDTHS = 15.0, (10, 20, 30, 40, 60, 80, 120, 200)
rows, summary = [], {}
for nodes, tokens, skew, limit in [(8, 32, 0.0, 8), (8, 32, 0.0, 4), (8, 32, 0.0, 2), (8, 32, 0.8, 8), (8, 32, 0.8, 4),
                                   (8, 32, 0.8, 2), (8, 8, 0.0, 4), (8, 128, 0.0, 4), (4, 32, 0.0, 4), (2, 32, 0.0, 2)]:
    base = C.Cluster(nodes=nodes)
    routed = [S.route(base, tokens, skew, limit, layer, C.plain_placement(base)) for layer in S.LAYERS]
    name = f"nodes={nodes} tokens={tokens} skew={skew} M={limit}"
    cells = {}
    for bw in BANDWIDTHS:
        cl = replace(base, inter_bytes_per_s=bw * 1e9)
        layers = [S.measure(cl, tokens, r) for r in routed]
        for overlap in (False, True):
            row = {"nodes": nodes, "tokens": tokens, "skew": skew, "limit": limit, "inter_GB_s": bw, "overlap": overlap,
                   **S.summarize(cl, tokens, layers, overlap)}
            rows.append(row)
            cells[bw, overlap] = row
    r = cells[40, False]
    compute_ms = r["base_ms"] + r["expert_ms"]
    summary[name] = {
        "compute_ms": compute_ms, "gamma": r["gamma"], "inter_copies_per_token": r["inter_copies_per_token"],
        "network_bound_below_GB_s": max((b for b in BANDWIDTHS if cells[b, False]["network_bound"]), default=None),
        "screen_threshold_GB_s": threshold_bandwidth(tokens, 9, C.WIDTH, 3, C.MOE_LAYERS, compute_ms / 1e3) / 1e9,
        "meets_budget_from_GB_s": min((b for b in BANDWIDTHS if cells[b, False]["tpot_ms"] <= BUDGET_MS), default=None),
        "meets_budget_with_overlap_from_GB_s":
            min((b for b in BANDWIDTHS if cells[b, True]["tpot_ms"] <= BUDGET_MS), default=None),
        "tpot_ms_at_40": r["tpot_ms"], "binding_at_40": r["binding"], "dense_tpot_ms": 1e3 * C.dense_tpot(base, tokens)}
    print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in summary[name].items()})
direct = S.measure(C.Cluster(), 32, S.route(C.Cluster(), 32, 0.0, 8, 0, C.plain_placement(C.Cluster())), dedup=False)
print(f"without deduplication, M=8: {direct[2]:.2f} slow copies per token")
path = labkit.write_run(S.LAB, "topology", rows, {
    "question": "Below which inter-node bandwidth does the network dominate, and what does the node limit save?",
    "workload": {"cluster": str(C.Cluster()), "context": C.CONTEXT, "tpot_budget_ms": BUDGET_MS},
    "aggregated_metrics": {**summary, "slow_copies_per_token_without_dedup": direct[2]},
    "known_limitations": ["SIMULATED: every bandwidth and FLOP rate is assumed", "no latency, no kernel overhead",
                          "the dense candidate has no tensor-parallel communication term"]})
print(f"wrote {len(rows)} rows to {path}")
