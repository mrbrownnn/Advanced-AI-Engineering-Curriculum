"""Lab D experiment 2 (STRESS TEST, not confirmatory): when does the gate fail?

It starts from full fine-tuning with 1,000 replay items and stops at the first
configuration that fails. A failure shows that the gate can catch forgetting. It does not
confirm the pre-registered hypothesis.

    python experiments/run_stress.py
"""
from common import LAB, LR, adapt, evaluate, labkit, line  # isort: skip
from dataclasses import asdict

SEED, REPLAY = 0, 1000
rows, stopped = [], None
for factor in (1, 3, 10):
    for epochs in (1, 3):
        deltas, gate = evaluate(adapt(None, SEED, REPLAY, lr=factor * LR, epochs=epochs))
        lost = [k for k in ("general", "safety", "over_refusal") if not gate[k]]
        rows.append({"lr_factor": factor, "epochs": epochs, "gate": gate, **{s: asdict(d) for s, d in deltas.items()}})
        print(f"lr x{factor:<2d} epochs {epochs}: {line(deltas, gate)}")
        if lost:
            stopped = f"lr x{factor}, {epochs} epochs: {lost}"
            break
    if stopped:
        break
print("stopped at", stopped or "the end of the grid without a retention failure")
path = labkit.write_run(LAB, "stress", rows, {
    "question": "Can this gate catch forgetting at all?",
    "workload": {"configuration": f"full fine-tuning, {REPLAY} replay items, seed {SEED}, lr {LR} x (1, 3, 10), epochs (1, 3)"},
    "aggregated_metrics": {"stopped_at": stopped},
    "known_limitations": ["exploratory", "one training seed", "a target-only failure does not stop the sweep"]})
print(f"wrote {len(rows)} rows to {path}")
