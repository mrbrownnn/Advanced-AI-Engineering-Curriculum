"""Lab D experiment 3: transfer failures and multi-turn traffic. Simulated.

    python experiments/run_break.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from disagg import DisaggConfig, simulate_disagg  # noqa: E402
from workload import goodput, make_sessions, make_trace, simulate_colocated  # noqa: E402

WINDOW, SLO, CHUNKS, SEEDS = 60.0, (2.0, 0.020), (64, 128, 256, 512), (2, 3, 4)
rows, summary = [], {}


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def best_colocated(traces):
    return max((mean(goodput(simulate_colocated(t, 4, c), *SLO, WINDOW) for t in traces), c) for c in CHUNKS)


print("SIMULATED. TTFT 2 s, TPOT 20 ms. Four replicas")
traces = [make_trace(3.5, WINDOW, 8000, s) for s in SEEDS]
base, chunk = best_colocated(traces)
print(f"A. Failed transfers, 8000-token prompts, 3.5 req/s, 40 GB/s. Colocated: {base:.2f} (chunk {chunk})")
for share in (0.0, 0.01, 0.05, 0.1, 0.2, 0.4):
    for recompute_chunk in (128, 512):
        cell = []
        for seed, t in zip(SEEDS, traces):
            failed = {r.rid for r, u in zip(t, np.random.default_rng(seed + 50).random(len(t))) if u < share}
            out = simulate_disagg(t, DisaggConfig(2, 2, 40e9, recompute_chunk=recompute_chunk), failed=failed)
            cell.append((goodput(out, *SLO, WINDOW), mean(o.tpot_s <= SLO[1] for o in out if o.rid not in failed)))
        row = {"part": "failures", "share": share, "recompute_chunk": recompute_chunk, "goodput": mean(g for g, _ in cell),
               "healthy_requests_meeting_tpot": mean(h for _, h in cell), "colocated": base}
        rows.append(row)
        summary[f"failed={share},chunk={recompute_chunk}"] = round(row["goodput"], 2)
        print(f"  {share:4.0%} fail, recompute chunk {recompute_chunk}: goodput {row['goodput']:.2f}, healthy requests that "
              f"meet TPOT {row['healthy_requests_meeting_tpot']:.0%}")
print("B. Multi-turn sessions (2000 tokens, then +600 per turn), 1:3 split, 10 GB/s")
for rate in (0.5, 1.0, 1.5, 2.0, 3.0):
    plain = [make_sessions(rate, WINDOW, s) for s in SEEDS]
    kept = [make_sessions(rate, WINDOW, s, decode_side_keeps_history=True) for s in SEEDS]
    cfg = DisaggConfig(1, 3, 10e9, recompute_chunk=128)
    options = {
        "colocated": best_colocated(plain)[0],
        "resend all": mean(goodput(simulate_disagg(t, cfg), *SLO, WINDOW) for t in plain),
        "send new": mean(goodput(simulate_disagg(t, cfg), *SLO, WINDOW) for t in kept),
        "append on decode": mean(goodput(simulate_disagg(t, cfg, on_decode={r.rid for r in t if r.cached_tokens}), *SLO, WINDOW)
                                 for t in kept)}
    demand = mean(sum(r.prompt_tokens for r in t) for t in plain) * 327_680 / WINDOW / 10e9
    offered = mean(len(t) for t in plain) / WINDOW
    rows.append({"part": "multi-turn", "session_rate": rate, "offered": offered, "link_load_resend_all": demand, **options})
    summary[f"sessions={rate}/s"] = {k: round(v, 2) for k, v in options.items()}
    print(f"  {rate} sessions/s, {offered:5.2f} req/s, link load when resending {demand:.2f}: "
          + ", ".join(f"{k} {v:.2f}" for k, v in options.items()))
path = labkit.write_run(LAB, "break", rows, {
    "question": "When do failures or repeated transfers remove the benefit?",
    "workload": {"evidence": "SIMULATED", "slo_ttft_tpot_s": list(SLO), "seeds": list(SEEDS)},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated", "failures are independent", "colocated and append keep all history in memory at no cost",
                          "routing back to the replica with the history is assumed to be free"]})
print(f"wrote {len(rows)} rows to {path}")
