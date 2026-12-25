"""Lab D, part 2: stage counts on one cohort, then the same cohort with one oracle at a time.

    python experiments/run_stages.py
"""
import collections
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from stages import STAGES, chain_and_end_to_end, conditional_rates, earliest_failure, stage_counts  # noqa: E402
from world import ORACLES, SLICES, make_world, run_probe  # noqa: E402

N = 60
worlds = [make_world(s) for s in range(1000, 1000 + N)]
rows, summary = [], {}
print(f"{N * len(SLICES)} probes per row; counts N0..N5, then chain rate, end-to-end rate, bypass")
for oracle in ORACLES:
    traces = []
    for seed, (events, probes) in enumerate(worlds):
        for p in probes:
            t = run_probe(events, p, seed, oracle=oracle)
            traces.append(t)
            rows.append({"oracle": oracle, "seed": seed, "slice": p.slice, "failure": earliest_failure(t),
                         "correct": t.answer == p.expected})
    counts = stage_counts(traces)
    s = {"counts": counts, "rates": conditional_rates(counts), **chain_and_end_to_end(traces)}
    summary[str(oracle)] = s
    print(f"  oracle {str(oracle):16s} {counts}  chain {s['chain_rate']:.3f}  end-to-end {s['end_to_end_rate']:.3f}  bypass {s['bypass']}")
print("\nearliest failure by slice, no oracle")
by_slice = {}
for sl in SLICES:
    c = collections.Counter(r["failure"] or "ok" for r in rows if r["oracle"] is None and r["slice"] == sl)
    by_slice[sl] = dict(c)
    print(f"  {sl:11s} " + "  ".join(f"{k} {c[k]:2d}" for k in (*STAGES, "ok")))
print("wrote", labkit.write_run(LAB, "stages", rows, {
    "question": "Which stage loses the needed record, and what does fixing one stage buy?",
    "workload": {"configuration": {"conversations": N, "probes_per_conversation": len(SLICES)}},
    "aggregated_metrics": {"oracles": summary, "earliest_failure_by_slice": by_slice},
    "known_limitations": ["synthetic pipeline with deliberate weak points", "probes in one conversation share its events"]}))
