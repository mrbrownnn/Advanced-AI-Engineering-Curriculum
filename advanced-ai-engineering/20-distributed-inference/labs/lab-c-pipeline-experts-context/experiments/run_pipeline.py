"""Lab C experiment 1: decode ring, one-shot prefill, and mixed work. Simulated.

    python experiments/run_pipeline.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from pipeline import one_shot_elapsed, ring_cycle, simulate_one_shot, simulate_ring, steady_state  # noqa: E402
from workloads import mixed_work  # noqa: E402

STEPS, SKIP, SEEDS = 400, 50, (1, 2, 3)
rows, summary = [], {"ring": {}, "mixed": {}}
print("SIMULATED. Fixed stage times: simulator against the formula")
for name, stage in {"balanced": [6.0] * 4, "one slow stage": [6.0, 6.0, 6.0, 9.0], "p=3": [5.0, 8.0, 5.0]}.items():
    for hop in (0.5, 4.0):
        for m in range(1, 8):
            hops = [hop] * len(stage)
            got = steady_state(simulate_ring(lambda b, k, i: stage[i], hops, m, 80), len(stage), 20)
            want = ring_cycle(stage, hops, m)
            rows.append({"part": "ring", "stages": name, "hop_ms": hop, "batches": m, "formula_ms": want, **got})
            if hop == 0.5:
                print(f"  {name:15s} m={m}: cycle {got['cycle_ms']:5.1f} ms (formula {want:5.1f}), "
                      f"{got['steps_per_s']:6.1f} steps/s, utilization {[round(u, 2) for u in got['utilization']]}")
summary["ring"]["largest_error_ms"] = max(abs(r["cycle_ms"] - r["formula_ms"]) for r in rows)
print(f"  largest difference over all {len(rows)} cells: {summary['ring']['largest_error_ms']:.2g} ms")
for m in (1, 4, 16):
    end = max(s.end for s in simulate_one_shot(lambda b, i: 6.0, [0.0] * 4, m))
    rows.append({"part": "one_shot", "batches": m, "elapsed_ms": end, "formula_ms": one_shot_elapsed(6.0, 4, m)})
    print(f"  one-shot prefill m={m:2d}: {end:.0f} ms, utilization {m * 6 / end:.0%}")
print("Mixed work: a prefill chunk (+20 ms per stage) rides on some batch-steps. Formula uses mean stage time")
for share in (0.0, 0.05, 0.2, 0.5, 1.0):
    for m in (1, 4, 8):
        stage, hops, cell = [6.0] * 4, [0.5] * 4, []
        for seed in SEEDS:
            work = mixed_work(stage, 20.0, share, seed, m, STEPS)
            spans = simulate_ring(work, hops, m, STEPS)
            got = steady_state(spans, 4, SKIP)
            n = m * (STEPS - SKIP - 1)
            mean = sum(work(b, k, 0) for b in range(m) for k in range(SKIP + 1, STEPS)) / n
            want = ring_cycle([mean] * 4, hops, m)
            ends = {(s.batch, s.step): s.end for s in spans if s.stage == 3}
            gaps = sorted(ends[b, k] - ends[b, k - 1] for b in range(m) for k in range(SKIP + 1, STEPS))
            cell.append({"part": "mixed", "chunk_share": share, "batches": m, "seed": seed, "formula_ms": want,
                         "mean_stage_ms": mean, "p99_gap_ms": gaps[int(0.99 * (len(gaps) - 1))], **got})
        rows += cell
        avg = {k: sum(c[k] for c in cell) / len(cell) for k in ("cycle_ms", "formula_ms", "p99_gap_ms")}
        error = avg["cycle_ms"] / avg["formula_ms"] - 1
        summary["mixed"][f"share={share},m={m}"] = {**{k: round(v, 2) for k, v in avg.items()}, "formula_misses_by": round(error, 3)}
        print(f"  chunk share {share:4.2f} m={m}: cycle {avg['cycle_ms']:6.1f} ms, formula {avg['formula_ms']:6.1f} ms "
              f"({error:+.0%}), p99 gap {avg['p99_gap_ms']:6.1f} ms")
path = labkit.write_run(LAB, "pipeline", rows, {
    "question": "Does the ring formula match an event simulation, and where does it stop matching?",
    "workload": {"evidence": "SIMULATED", "steps": STEPS, "skipped_steps": SKIP, "chunk_ms_per_stage": 20.0},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated; fixed or two-valued stage times", "no backward work exists in any timeline",
                          "chunks arrive at random, not from a scheduler"]})
print(f"wrote {len(rows)} rows to {path}")
