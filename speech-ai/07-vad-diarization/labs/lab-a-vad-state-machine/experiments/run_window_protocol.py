"""Lab A experiment 1: is the AUC loss at 20 ms caused by the window protocol?

Same recordings and same toy VAD weights for every row. Only the windows and the state
reset change. All scores are read at 20 ms frames, except the 32 ms native reference.

    python experiments/run_window_protocol.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from vad import energy_db, energy_scores, make_windows, to_frames  # noqa: E402
from vad_metrics import roc_auc  # noqa: E402
from vadkit import NATIVE, NOISES, frame_labels, load, recording  # noqa: E402

HOP, SNRS, PER_CELL = 320, (-5, 0, 5, 10, 20), 8
model = load()
rows, pooled = [], {}
for kind in NOISES:
    for snr in SNRS:
        cell = {}
        for i in range(PER_CELL):
            x, mask = recording((7, NOISES.index(kind), snr + 5, i), kind, snr)
            y20, y32 = frame_labels(mask, HOP), frame_labels(mask, NATIVE)
            native = make_windows(x, HOP, "native")
            keep, cold = model.probs(native), model.probs(native, reset="window")
            out = {"native 32 ms, state kept": (y32, keep), "native 32 ms, state reset": (y32, cold),
                   "native read at 20 ms, state kept": (y20, to_frames(keep, NATIVE, HOP, len(y20))),
                   "energy 20 ms": (y20, energy_scores(energy_db(x, HOP, HOP)))}
            for mode in ("padded", "rechunked"):
                w = make_windows(x, HOP, mode)
                out[f"{mode} 20 ms, state kept"] = (y20, model.probs(w))
                out[f"{mode} 20 ms, state reset"] = (y20, model.probs(w, reset="window"))
            for name, (y, s) in out.items():
                cell.setdefault(name, []).append((y, s))
                pooled.setdefault(name, []).append((y, s))
        for name, parts in cell.items():
            rows.append({"noise": kind, "snr_db": snr, "protocol": name,
                         "auc": roc_auc(*(np.concatenate(p) for p in zip(*parts)))})


def boot(name, reference, n=120):
    """95% interval of AUC(name) - AUC(reference), resampling recordings."""
    rng, a, b = np.random.default_rng(0), pooled[name], pooled[reference]
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(a), len(a))
        diffs.append(np.subtract(*(roc_auc(*(np.concatenate([p[i][k] for i in pick]) for k in (0, 1))) for p in (a, b))))
    return [float(q) for q in np.quantile(diffs, [0.025, 0.975])]


ref = "native 32 ms, state kept"
summary = {}
for name, parts in pooled.items():
    auc = roc_auc(*(np.concatenate(p) for p in zip(*parts)))
    summary[name] = {"auc": auc, "ci95_minus_reference": boot(name, ref)}
print(f"{'protocol':36s} {'AUC':>6s}  minus 32 ms native [95% CI]")
for name, s in summary.items():
    lo, hi = s["ci95_minus_reference"]
    print(f"{name:36s} {s['auc']:.3f}  {s['auc'] - summary[ref]['auc']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("\nAUC by noise family and SNR")
for name in (ref, "native read at 20 ms, state kept", "padded 20 ms, state reset", "energy 20 ms"):
    for kind in NOISES:
        cells = [r["auc"] for r in rows if r["protocol"] == name and r["noise"] == kind]
        print(f"{name:36s} {kind:7s} " + "  ".join(f"{s:+d} dB {a:.2f}" for s, a in zip(SNRS, cells)))
path = labkit.write_run(LAB, "window-protocol", rows, {
    "question": "Do native windows with kept state restore the AUC lost by a 20 ms fixed-frame protocol?",
    "workload": {"configuration": f"synthetic audio, {len(pooled[ref])} recordings of 8 s, toy GRU VAD"},
    "aggregated_metrics": summary,
    "confidence": {"method": "bootstrap over recordings", "confidence_level": 0.95, "intervals": "inside aggregated_metrics"},
    "known_limitations": ["toy VAD on synthetic audio; not a measurement of Silero or TEN VAD"]})
print(f"wrote {len(rows)} rows to {path}")
