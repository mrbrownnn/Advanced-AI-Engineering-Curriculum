"""Lab A experiment 1: where do tones go when the rate drops without a filter?

    python experiments/run_alias.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from measure import tone_level_db  # noqa: E402
from resample import PRESETS, alias_frequency, downmix, pick_nearest, resample  # noqa: E402
from signals import db, tone  # noqa: E402

CASES = [(9000, 48000, 16000), (12000, 48000, 16000), (20000, 48000, 16000), (9000, 22050, 16000),
         (9000, 44100, 16000), (12000, 44100, 16000), (30000, 96000, 44100)]


def spectrum_peak(y, fs):
    """Strongest frequency in the output, found without assuming the prediction."""
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return float(np.argmax(spec) * fs / len(y))


rows = []
for f, fin, fout in CASES:
    x = tone(f, fin, 0.5)
    for name in ["no filter", *PRESETS]:
        y = pick_nearest(x, fin, fout) if name == "no filter" else resample(x, fin, fout, PRESETS[name])
        y = y[400:-400]
        fa = alias_frequency(f, fout)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        keep = np.abs(np.arange(len(spec)) * fout / len(y) - fa) > 30
        rows.append({"tone_hz": f, "fin": fin, "fout": fout, "resampler": name, "predicted_hz": fa,
                     "peak_hz": spectrum_peak(y, fout), "level_at_prediction_db": tone_level_db(y, fa, fout),
                     "largest_other_line_db": db(max(2 * spec[keep].max() / np.hanning(len(y)).sum(), 1e-10))})
for r in rows:
    print(f"{r['tone_hz']:6d} Hz {r['fin']}->{r['fout']}  {r['resampler']:18s} predicted {r['predicted_hz']:7.0f}  "
          f"peak {r['peak_hz']:7.0f} Hz  level {r['level_at_prediction_db']:7.1f} dB  "
          f"next line {r['largest_other_line_db']:7.1f} dB")

left_only = np.stack([tone(1000, 16000, 0.5), np.zeros(8000)], axis=1)
mix = {k: tone_level_db(downmix(left_only, m), 1000, 16000) for k, m in (("s16", 1.0), ("float", None))}
print(f"left-only 1 kHz tone after the downmix rule: s16 {mix['s16']:.2f} dB, float {mix['float']:.2f} dB")

slices = [r for r in rows if r["resampler"] == "no filter"]
path = labkit.write_run(LAB, "alias", rows, {
    "question": "Do unfiltered tones land where the folding rule predicts, and what does a filter leave?",
    "workload": {"configuration": "0.5 s tones of amplitude 1; 400 output samples dropped at each end"},
    "aggregated_metrics": {"worst_peak_error_hz": max(abs(r["peak_hz"] - r["predicted_hz"]) for r in slices),
                           "downmix_left_only_db": mix},
    "known_limitations": ["presets model library parameters; no library was run",
                          "a fractional ratio cannot be sliced; the nearest input sample is used instead"]})
print(f"wrote {len(rows)} rows to {path}")
