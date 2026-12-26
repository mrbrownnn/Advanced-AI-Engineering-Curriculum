"""Lab B experiment 2: when could cross-node TP8 match TP4 inside one node? DERIVED, not measured.

    python experiments/run_link_grid.py

Same 8 GPUs, two plans: 2 replicas of TP4 (one per node) or 1 replica of TP8 over both nodes.
All link values are the Lesson 20.2 assumptions, and the inter-node link is varied.
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from collective_model import (all_reduce_time, largest_all_reduce_time_to_match, message_bytes,  # noqa: E402
                              step_time)

SINGLE_S, LAYERS, BATCH, D_MODEL = 0.060, 80, 64, 8192
size = message_bytes(BATCH, D_MODEL, 2)
tp4 = step_time(SINGLE_S, 4, LAYERS, all_reduce_time(size, 4, 15e-6, 200e9))
same_latency = largest_all_reduce_time_to_match(tp4, SINGLE_S, 8, LAYERS)
same_rate = largest_all_reduce_time_to_match(tp4 / 2, SINGLE_S, 8, LAYERS)
print("DERIVED from assumed inputs")
print(f"TP4 in one node: step {tp4 * 1e3:.2f} ms; two replicas give {2 * BATCH / tp4:.0f} tokens/s")
print(f"TP8 matches the TP4 step time if one all-reduce takes <= {same_latency * 1e6:.1f} us")
print(f"TP8 matches the rate of two TP4 replicas if one all-reduce takes <= {same_rate * 1e6:.1f} us")
rows = []
for alpha in (5e-6, 15e-6, 40e-6):
    for b in (20e9, 40e9, 100e9, 200e9):
        t = all_reduce_time(size, 8, alpha, b)
        step = step_time(SINGLE_S, 8, LAYERS, t)
        rows.append({"alpha_s": alpha, "b_bus": b, "t_ar_s": t, "step_s": step, "tokens_per_s": BATCH / step,
                     "beats_tp4_latency": step <= tp4, "matches_two_tp4_rate": step <= tp4 / 2})
        print(f"  alpha {alpha * 1e6:3.0f} us  B {b / 1e9:4.0f} GB/s: step {step * 1e3:6.2f} ms, {BATCH / step:6.0f} tokens/s"
              f"  latency {'win ' if step <= tp4 else 'lose'}  rate {'win' if step <= tp4 / 2 else 'lose'}")
path = labkit.write_run(LAB, "link-grid", rows, {
    "question": "Which inter-node link would let TP8 across nodes match TP4 replicas?",
    "workload": {"evidence": "DERIVED", "single_rank_step_s": SINGLE_S, "layers": LAYERS, "message_bytes": size},
    "aggregated_metrics": {"max_t_ar_same_latency_s": same_latency, "max_t_ar_same_rate_s": same_rate},
    "known_limitations": ["ideal compute split", "no overlap, congestion, or topology-aware algorithm"]})
print(f"wrote {len(rows)} rows to {path}")
