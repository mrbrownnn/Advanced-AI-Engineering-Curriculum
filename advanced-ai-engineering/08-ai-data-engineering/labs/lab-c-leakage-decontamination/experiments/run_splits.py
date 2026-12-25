"""Lab C, part 2: which split predicts deployment accuracy?

    python experiments/run_splits.py [seeds]
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from splits import audit_split, split_rows  # noqa: E402
from world import fit_and_score, make_events  # noqa: E402

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rows = []
for seed in range(SEEDS):
    bias = {}
    log = make_events(seed, bias=bias)
    # The truth: train on the whole log, then serve the next period.
    truth = {"new entities": fit_and_score(log, make_events(10_000 + seed, start=1.0, end=1.3, first_id=1000)),
             "returning entities": fit_and_score(log, make_events(20_000 + seed, start=1.0, end=1.3, bias=bias))}
    held = {f"e{i}" for i in range(75)}
    n = len(log)
    splits = {"random rows": (list(range(n // 4, n)), list(range(n // 4))),
              "by entity": split_rows(log, held_out=held)[:2],
              "by time": split_rows(log, cutoff=0.75)[:2],
              "entity and time": split_rows(log, cutoff=0.75, held_out=held)[:2]}
    for name, (tr, te) in splits.items():
        rows.append({"seed": seed, "split": name, "estimate": fit_and_score([log[i] for i in tr], [log[i] for i in te]),
                     "train": len(tr), "test": len(te), **truth, **audit_split(log, tr, te)})

summary = {}
print(f"mean over {SEEDS} seeds; +- is a 95% interval on the mean paired gap (estimate minus deployment)")
for name in ("random rows", "by entity", "by time", "entity and time"):
    sub = [r for r in rows if r["split"] == name]
    line = {"estimate": float(np.mean([r["estimate"] for r in sub]))}
    text = f"{name:16s} estimate {line['estimate']:.3f}"
    for target in truth:
        g = np.array([r["estimate"] - r[target] for r in sub])
        half = 1.96 * g.std(ddof=1) / len(g) ** 0.5
        line[f"gap, {target}"] = [round(float(g.mean()), 4), round(float(half), 4)]
        text += f" | {target}: {g.mean():+.3f} +- {half:.3f}"
    line |= {k: float(np.mean([r[k] for r in sub])) for k in ("shared_entities", "test_rows_before_train_end", "train", "test")}
    summary[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in line.items()}
    print(text + f" | shared entities {line['shared_entities']:.0f}, early test rows {line['test_rows_before_train_end']:.0f}, test n {line['test']:.0f}")
for target in truth:
    print(f"deployment accuracy, {target}: {np.mean([r[target] for r in rows]):.3f}")

path = labkit.write_run(LAB, "splits", rows, {
    "question": "Which split unit estimates accuracy for the intended deployment population?",
    "workload": {"configuration": f"{SEEDS} seeds, 300 entities x 12 events; entity bias sd 1.5; the effect of x fades with time"},
    "aggregated_metrics": summary,
    "confidence": {"method": "normal interval on paired gaps over seeds", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["the entity bias and the fading effect are planted", "one small model"],
})
print(f"wrote {path}")
