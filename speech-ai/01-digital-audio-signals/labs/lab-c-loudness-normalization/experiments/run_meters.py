"""Lab C experiment 1: two meters, two sample rates, silence, and short clips.

    python experiments/run_meters.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from scipy import signal  # noqa: E402

from loudness import block_mean_squares, integrated_lufs, k_filters, loudness_of, rms_dbfs  # noqa: E402
from signals import FRICATIVES, to_int16, utterance  # noqa: E402

FS = 48000
rows = []


def speech(seed, seconds):
    """Concatenated utterances cut to length; a new random speaker for each."""
    rng = np.random.default_rng(seed)
    parts, n = [], 0
    while n < seconds * FS:
        parts.append(utterance(rng, FS, level_db=-26 + rng.uniform(-3, 3), noise_db=-70)[0])
        n += len(parts[-1])
    return np.concatenate(parts)[:round(seconds * FS)]


base = [speech(i, 15) for i in range(6)]
print("two meters at 48 kHz, and at 16 kHz where the table coefficients do not belong")
for seconds in (0.5, 1, 3, 10, 15, 60):
    for i, x in enumerate(base):
        x = np.tile(x, 4) if seconds == 60 else x[-round(seconds * FS):]
        low = signal.resample_poly(x, 1, 3)
        rows.append({"part": "meters", "seconds": seconds, "clip": i,
                     "designed_48k": integrated_lufs(x, FS), "table_48k": integrated_lufs(x, FS, "table"),
                     "designed_16k": integrated_lufs(low, 16000), "table_at_16k": integrated_lufs(low, 16000, "table")})
    r = [q for q in rows if q["seconds"] == seconds]
    gap = lambda k: max(abs(q[k] - q["table_48k"]) for q in r)
    print(f"  {seconds:4} s  max |gap| to the 48 kHz table meter: designed 48k {gap('designed_48k'):.3f} LU   "
          f"designed 16k {gap('designed_16k'):.3f} LU   table at 16k {gap('table_at_16k'):.3f} LU")

print("the same meters on one sound at a time")
for name, (lo, hi) in {**FRICATIVES, "low voice band": (80, 300)}.items():
    b = signal.firwin(2047, (lo, hi), pass_zero=False, fs=FS)
    x = 0.05 * signal.fftconvolve(np.random.default_rng(3).standard_normal(5 * FS), b, mode="same")
    r = {"part": "bands", "band": name, "designed_48k": integrated_lufs(x, FS), "table_48k": integrated_lufs(x, FS, "table")}
    rows.append(r)
    print(f"  noise {lo}-{hi} Hz: designed - table = {r['designed_48k'] - r['table_48k']:+.3f} LU")

print("silence fraction: gated loudness, ungated K-weighted loudness, plain RMS")
silence = {}
for frac in (0.0, 0.25, 0.5, 0.6, 0.75, 0.9):
    for i, x in enumerate(base):
        y = np.concatenate([x[:6 * FS], np.zeros(round(6 * FS * frac / (1 - frac)))])
        k = y
        for b, a in k_filters(FS, "designed"):
            k = signal.lfilter(b, a, k)
        rows.append({"part": "silence", "fraction": frac, "clip": i, "gated": integrated_lufs(y, FS),
                     "ungated_k": loudness_of(block_mean_squares(k, FS)), "rms": rms_dbfs(y)})
    r = [q for q in rows if q["part"] == "silence" and q["fraction"] == frac]
    silence[frac] = {"gated_minus_ungated_k": [min(q["gated"] - q["ungated_k"] for q in r),
                                               max(q["gated"] - q["ungated_k"] for q in r)],
                     "gated_minus_rms": [min(q["gated"] - q["rms"] for q in r), max(q["gated"] - q["rms"] for q in r)]}
    s = silence[frac]
    print(f"  silent {frac:.0%}: gated - ungated K {s['gated_minus_ungated_k'][0]:5.2f} to "
          f"{s['gated_minus_ungated_k'][1]:5.2f} dB   gated - RMS {s['gated_minus_rms'][0]:5.2f} to "
          f"{s['gated_minus_rms'][1]:5.2f} dB   (10 log10 of the kept share: {-10 * np.log10(1 - frac):.2f})")

refused = {}
for name, bad in (("300 ms clip", base[0][:round(0.3 * FS)]), ("int16 array", to_int16(base[0]))):
    try:
        refused[name] = f"returned {integrated_lufs(bad, FS)}"
    except (ValueError, TypeError) as e:
        refused[name] = f"{type(e).__name__}: {e}"
    print(f"{name}: {refused[name]}")

path = labkit.write_run(LAB, "meters", rows, {
    "question": "Do two K-weighting implementations agree, and what does gating change?",
    "workload": {"configuration": "6 synthetic clips per duration; a clip is the unit"},
    "aggregated_metrics": {"silence": {str(k): v for k, v in silence.items()}, "refused": refused},
    "known_limitations": ["two filter sets in one meter, not pyloudnorm and torchaudio", "synthetic clips"]})
print(f"wrote {len(rows)} rows to {path}")
