"""Lab B experiment 2: add the heuristics in the order of the paper's Table 7 (Lesson 6.5).

Simulated decoder: compare the order and the hidden costs, never the WER values with the paper.

    python experiments/run_ablation.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from attribution import silent_insertions  # noqa: E402
from bugged_transcribe import Options, transcribe  # noqa: E402
from guards import Thresholds  # noqa: E402
from toy_longform import make_recording  # noqa: E402
from wordtools import edit_distance  # noqa: E402

FILES = [make_recording(300 + i) for i in range(16)]
base = dict(beam=1, temperatures=(0.0,), thresholds=Thresholds(None, None, None),
            condition_on_previous_text=False, initial_constraint=False)
STEPS = [("greedy only", {}), ("+ beam search", {"beam": 5}),
         ("+ temperature fallback", {"temperatures": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                     "thresholds": Thresholds(2.4, -1.0, None)}),
         ("+ no-speech skip", {"thresholds": Thresholds(2.4, -1.0, 0.6)}),
         ("+ previous text", {"condition_on_previous_text": True}),
         ("+ initial timestamp constraint", {"initial_constraint": True})]
rows, table, previous = [], {}, None
rng = np.random.default_rng(0)
for name, change in STEPS:
    base.update(change)
    per_file = []
    for rec in FILES:
        segments, log = transcribe(rec, Options(**base))
        ref = [w for u in rec.utterances for w in u.words]
        r = {"step": name, "file": rec.seed, "words": len(ref),
             "errors": edit_distance(ref, [w for *_, ws in segments for w in ws]),
             "silent_insertions": silent_insertions(segments, [(u.start, u.end) for u in rec.utterances]),
             "skipped": sum(x["skipped"] for x in log), "decodes": sum(x["attempts"] for x in log)}
        per_file.append(r["errors"] / r["words"])
        rows.append(r)
    per_file = np.array(per_file)
    mine = [r for r in rows if r["step"] == name]
    out = {"mean_wer": float(per_file.mean()), "silent_insertions": sum(r["silent_insertions"] for r in mine),
           "skipped": sum(r["skipped"] for r in mine), "decodes": sum(r["decodes"] for r in mine)}
    if previous is not None:
        d = per_file - previous
        boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        out["change"] = [float(d.mean()), *map(float, np.quantile(boot, [0.025, 0.975]))]
        out["files_worse"] = int((d > 0).sum())
    previous, table[name] = per_file, out
    change_text = "" if "change" not in out else \
        f"change {out['change'][0]:+.4f} [{out['change'][1]:+.4f}, {out['change'][2]:+.4f}], worse in {out['files_worse']}/16 files"
    print(f"{name:32s} WER {out['mean_wer']:.4f} silent-ins {out['silent_insertions']:4} skipped {out['skipped']:3} "
          f"decodes {out['decodes']}  {change_text}")
path = labkit.write_run(LAB, "ablation", rows, {
    "question": "What does each long-form heuristic change, on average and per file?",
    "workload": {"configuration": "16 simulated 20 min timelines; heuristics added in Table 7 order"},
    "aggregated_metrics": table,
    "confidence": {"method": "paired bootstrap over files", "confidence_level": 0.95, "intervals": "inside each step"},
    "known_limitations": ["simulated decoder; effect sizes follow from toy_longform.Assume"]})
print(f"wrote {len(rows)} rows to {path}")
