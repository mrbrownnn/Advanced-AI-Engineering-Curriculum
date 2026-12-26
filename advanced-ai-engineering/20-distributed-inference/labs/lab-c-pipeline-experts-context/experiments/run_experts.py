"""Lab C experiment 2: expert skew and redundant copies. Simulated.

    python experiments/run_experts.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from experts import add_copies, rank_loads, slowdown  # noqa: E402
from workloads import contiguous_placement, expert_assignments  # noqa: E402

EXPERTS, RANKS, TOKENS, TOP_K, SEEDS = 64, 8, 4096, 8, (1, 2, 3, 4, 5)
rows, summary = [], {}
print("SIMULATED. Worst rank / mean rank. Copies are chosen on one batch and tested on the same and on a new batch")
for skew in (0.0, 0.5, 1.0, 1.5):
    for copies in (0, 1, 2, 4, 8):
        cell = []
        for seed in SEEDS:
            seen = expert_assignments(EXPERTS, TOKENS, TOP_K, skew, seed)
            # "drift": the same popularity curve, but other experts are hot.
            drift = expert_assignments(EXPERTS, TOKENS, TOP_K, skew, seed + 100)
            base = contiguous_placement(EXPERTS, RANKS)
            place = add_copies(seen, base, copies)
            before, after = rank_loads(seen, base), rank_loads(seen, place)
            cell.append({"skew": skew, "copies": copies, "seed": seed, "used": sum(map(len, place)) - EXPERTS,
                         "slowdown": slowdown(after), "slowdown_drift": slowdown(rank_loads(drift, place)),
                         "worst_load": max(after), "worst_load_ratio": max(after) / max(before),
                         "hottest_expert_share_of_worst_rank": max(seen[e] for e in base[before.index(max(before))]) / max(before)})
        rows += cell
        avg = {k: sum(c[k] for c in cell) / len(cell) for k in cell[0] if k != "seed"}
        summary[f"skew={skew},copies={copies}"] = {k: round(v, 3) for k, v in avg.items()}
        print(f"  skew {skew} copies {copies} (used {avg['used']:.1f}): slowdown {avg['slowdown']:.2f}, worst load x "
              f"{avg['worst_load_ratio']:.2f}, after popularity drift {avg['slowdown_drift']:.2f}")
path = labkit.write_run(LAB, "experts", rows, {
    "question": "Do redundant experts cut the worst rank load in proportion to the split?",
    "workload": {"evidence": "SIMULATED", "experts": EXPERTS, "ranks": RANKS, "tokens": TOKENS, "top_k": TOP_K},
    "aggregated_metrics": summary,
    "known_limitations": ["rank time is taken as proportional to assignments", "synthetic popularity curve",
                          "no all-to-all time"]})
print(f"wrote {len(rows)} rows to {path}")
