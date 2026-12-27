"""Lab A experiment 2: replay stored scores through different rules, then break the setup.

The model runs once per recording. Everything after that is replay.

    python experiments/run_segment_rules.py
"""
import pathlib
import sys

import numpy as np
from scipy.signal import resample_poly

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from vad import make_windows, segments  # noqa: E402
from vad_metrics import all_speech_f1, detection_error_rate, f1, roc_auc  # noqa: E402
from vadkit import NATIVE, NOISES, frame_labels, load, recording  # noqa: E402

RULES = {"default": {}, "one threshold": {"neg_threshold": 0.5}, "threshold 0.1": {"threshold": 0.1},
         "min silence 50 ms": {"min_silence_ms": 50}, "min silence 400 ms": {"min_silence_ms": 400},
         "min speech 600 ms": {"min_speech_ms": 600}, "no padding": {"pad_ms": 0}}
SETS = {  # noise, SNR, speech share, sample rate of the audio handed to the 16 kHz path
    "mixed noise, 10 dB": (None, 10, 0.5, 16000), "babble, -5 dB": ("babble", -5, 0.5, 16000),
    "8 kHz audio in the 16 kHz path": (None, 10, 0.5, 8000), "speech-heavy, 10 dB": (None, 10, 0.85, 16000)}
model = load()
rows, table = [], {}
for set_index, (name, (kind, snr, share, sr)) in enumerate(SETS.items()):
    stored = []
    for i in range(12):
        x, mask = recording((11, set_index, i), kind or NOISES[i % 3], snr, 8.0, share)
        if sr == 8000:                        # half as many samples, and nobody tells the VAD
            x, mask = resample_poly(x, 1, 2), mask[::2]
        stored.append((mask, model.probs(make_windows(x, NATIVE, "native"))))
    y = np.concatenate([frame_labels(m, NATIVE) for m, _ in stored])
    p = np.concatenate([q for _, q in stored])
    prior = float(y.mean())
    table[name] = {"prior": prior, "auc": roc_auc(y, p), "f1_at_0.5": f1(y, p >= 0.5),
                   "all_speech_f1": all_speech_f1(prior), "detection_error_rate": {}}
    for rule, kw in RULES.items():
        ders = []
        for i, (mask, probs) in enumerate(stored):
            segs = segments(probs, **kw)
            ders.append(detection_error_rate(mask, segs))
            rows.append({"set": name, "rule": rule, "recording": i, "der": ders[-1], "segments": len(segs),
                         "bursts": int(np.diff(mask.astype(int), prepend=0).clip(0).sum())})
        got = [r for r in rows if r["set"] == name and r["rule"] == rule]
        table[name]["detection_error_rate"][rule] = float(np.mean(ders))
        table[name].setdefault("segments_per_burst", {})[rule] = \
            sum(r["segments"] for r in got) / sum(r["bursts"] for r in got)
for name, t in table.items():
    print(f"\n{name}: prior {t['prior']:.2f}  AUC {t['auc']:.3f}  F1@0.5 {t['f1_at_0.5']:.3f}  "
          f"all-speech F1 {t['all_speech_f1']:.3f}")
    for rule, d in t["detection_error_rate"].items():
        print(f"    {rule:20s} detection error rate {d:.3f}   segments per true burst {t['segments_per_burst'][rule]:.2f}")
path = labkit.write_run(LAB, "segment-rules", rows, {
    "question": "Which parameter owns each segment error, and which set flatters F1?",
    "workload": {"configuration": "4 sets x 12 synthetic recordings of 8 s, stored toy VAD scores"},
    "aggregated_metrics": table,
    "known_limitations": ["toy VAD on synthetic audio", "mean of per-recording rates, no interval"]})
print(f"wrote {len(rows)} rows to {path}")
