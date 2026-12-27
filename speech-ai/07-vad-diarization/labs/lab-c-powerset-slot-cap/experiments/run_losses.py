"""Lab C: multi-label PIT against powerset, on the same chunks and the same data order.

    python experiments/run_losses.py
"""
import pathlib
import sys
import time

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from frame_score import der, frame_errors, miss_floor  # noqa: E402
from powerset import (decode_multilabel, decode_powerset, keep_most_talkative, pit_bce, pit_powerset,  # noqa: E402
                      powerset_classes)
from segkit import chunks, predict, train  # noqa: E402

K, THRESHOLDS = 3, [round(0.1 * i, 1) for i in range(1, 10)]
parts = [chunks((1, s), 700, s) for s in (1, 2, 3)]
x = torch.cat([p[0] for p in parts])
y = torch.cat([keep_most_talkative(p[1], K) for p in parts])
start = time.perf_counter()
models = {"multi-label": train(K, pit_bce, x, y)}
for m in (2, 3):
    models[f"powerset m={m}"] = train(len(powerset_classes(K, m)), lambda a, b, m=m: pit_powerset(a, b, m), x, y)
print(f"trained {len(models)} models in {time.perf_counter() - start:.1f} s; final losses "
      + ", ".join(f"{k} {v.final_loss:.3f}" for k, v in models.items()))

rows, report = [], {}
for set_name, speakers in {"3 speakers (at the cap)": 3, "4 speakers (above the cap)": 4}.items():
    tx, ty = chunks((2, speakers), 400, speakers)
    ref = ty.numpy() > 0.5
    outputs = {}
    for name, model in models.items():
        logits = predict(model, tx)
        if name == "multi-label":
            outputs |= {f"multi-label t={t}": decode_multilabel(logits, t) for t in THRESHOLDS}
        else:
            outputs[name] = decode_powerset(logits, K, int(name[-1]))
    table = {}
    for name, hyp in outputs.items():
        e = frame_errors(ref, hyp.numpy())
        depth = e["depth"]
        silent = depth == 0
        cell = {"der": der(e), "false_alarm_speakers_per_silent_frame": float(e["fa"][silent].mean())}
        for label, mask in {"1": depth == 1, "2": depth == 2, "3+": depth >= 3}.items():
            cell[f"der_depth_{label}"] = der(e, mask)
            rows.append({"set": set_name, "system": name, "depth": label, "frames": int(mask.sum()),
                         **{k: int(e[k][mask].sum()) for k in ("miss", "fa", "confusion")}})
        deep = depth >= 3
        cell["miss_depth_3+"] = int(e["miss"][deep].sum())
        cell["overlap_der"] = der(e, depth >= 2)
        table[name] = cell
    floors = {f"m={m}": miss_floor(ref.sum(2), m) for m in (2, 3)}
    report[set_name] = {"systems": table, "miss_floor": floors, "deep_share": float((ref.sum(2) >= 3).mean())}
    print(f"\n{set_name}: {report[set_name]['deep_share']:.1%} of frames have 3+ speakers; miss floor {floors}")
    print(f"{'system':20s} {'DER':>6s} {'depth1':>7s} {'depth2':>7s} {'depth3+':>8s} {'overlap':>8s} {'miss at 3+':>11s} {'/ floor m=2':>12s}")
    for name, c in table.items():
        print(f"{name:20s} {c['der']:6.3f} {c['der_depth_1']:7.3f} {c['der_depth_2']:7.3f} {c['der_depth_3+']:8.3f} "
              f"{c['overlap_der']:8.3f} {c['miss_depth_3+']:11d} {c['miss_depth_3+'] / floors['m=2']:12.2f}")
    curve = [table[f"multi-label t={t}"]["overlap_der"] for t in THRESHOLDS]
    report[set_name]["overlap_der_range_over_thresholds"] = [min(curve), max(curve)]
    print(f"multi-label overlap DER over thresholds: {min(curve):.3f} to {max(curve):.3f}")
path = labkit.write_run(LAB, "losses", rows, {
    "question": "Does powerset training remove the threshold, and does m = 2 cost exactly its floor?",
    "workload": {"configuration": "2100 training chunks with 1-3 speakers, 500 steps, 400 test chunks per set"},
    "aggregated_metrics": report,
    "known_limitations": ["synthetic additive features, no audio", "one training seed", "tiny network"]})
print(f"wrote {len(rows)} rows to {path}")
