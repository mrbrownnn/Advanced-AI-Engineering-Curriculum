"""Lab A experiment 2: measured edges, stop bands, disagreement on speech-like audio, and cost.

    python experiments/run_response.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from measure import edge_hz, max_abs_diff, tone_level_db  # noqa: E402
from resample import PRESETS, alias_frequency, kernel_plan, resample  # noqa: E402
from signals import db, rms, tone, utterance  # noqa: E402

OUT = 16000
GRID = [1000, *range(4000, 10600, 100)]
rows, summary = [], {}


def response(convert, fin):
    """Level (dB) of a unit tone after conversion, read at its in-band or folded frequency."""
    out = []
    for f in GRID:
        if f == OUT / 2:
            f += 10                     # exactly Nyquist has no defined level
        y = convert(tone(f, fin, 0.12))
        out.append(tone_level_db(y[150:-150], alias_frequency(f, OUT), OUT))
    return out


at = {f: i for i, f in enumerate(GRID)}
for fin in (22050, 44100, 48000):
    for name, preset in PRESETS.items():
        levels = response(lambda x: resample(x, fin, OUT, preset), fin)
        plan = kernel_plan(fin, OUT, preset)
        speech, _ = utterance(np.random.default_rng(1), fin, syllables=8)
        start = time.perf_counter()
        resample(speech, fin, OUT, preset)
        cost = 1000 * (time.perf_counter() - start) / (len(speech) / fin)
        rows += [{"fin": fin, "resampler": name, "tone_hz": f, "level_db": v} for f, v in zip(GRID, levels)]
        summary[f"{fin} / {name}"] = s = {
            "taps": plan.taps, "designed_cutoff_hz": plan.cutoff_hz, "edge_1db_hz": edge_hz(GRID, levels, 1),
            "edge_6db_hz": edge_hz(GRID, levels, 6),
            "mean_7300_7900_db": float(np.mean([levels[at[f]] for f in range(7300, 8000, 100)])),
            "alias_of_8500_db": levels[at[8500]], "alias_of_10500_db": levels[at[10500]], "ms_per_audio_s": cost}
        print(f"{fin} {name:18s} taps {s['taps']:4d}  cutoff {s['designed_cutoff_hz']:5.0f}  -1 dB at "
              f"{s['edge_1db_hz']:5.0f}  -6 dB at {s['edge_6db_hz']:5.0f}  7.3-7.9k {s['mean_7300_7900_db']:7.1f} dB  "
              f"8.5k alias {s['alias_of_8500_db']:7.1f}  10.5k alias {s['alias_of_10500_db']:7.1f} dB  "
              f"{cost:5.1f} ms/s")



def chain(*rates):
    def convert(x):
        for a, b in zip(rates, rates[1:]):
            x = resample(x, a, b, PRESETS["torchaudio hann"])
        return x
    return response(convert, rates[0])


paths = {"48-16": chain(48000, 16000), "48-44.1-16": chain(48000, 44100, 16000),
         "48-16-44.1-16": chain(48000, 16000, 44100, 16000)}
double = {f: {name: levels[at[f]] for name, levels in paths.items()} for f in (6000, 7000, 7500, 7900)}
for f, v in double.items():
    print(f"{f} Hz after each conversion path:", "  ".join(f"{k} {d:.2f} dB" for k, d in v.items()))

clips = [utterance(np.random.default_rng(100 + i), 44100, syllables=6)[0] for i in range(5)]
diffs = {}
for name in PRESETS:
    if name == "torchaudio hann":
        continue
    worst = 0.0
    residual = []
    for x in clips:
        a, b = resample(x, 44100, OUT, PRESETS["torchaudio hann"]), resample(x, 44100, OUT, PRESETS[name])
        worst = max(worst, max_abs_diff(a, b, 100))
        residual.append(db(max(rms(a - b), 1e-10) / rms(a)))
    diffs[name] = {"max_abs_diff": worst, "rms_diff_relative_db": float(np.mean(residual))}
    print(f"speech-like, torchaudio hann against {name:18s} max |diff| {worst:.4f} "
          f"({worst * 32768:.0f} LSB), RMS diff {diffs[name]['rms_diff_relative_db']:.1f} dB")

native, _ = utterance(np.random.default_rng(5), OUT)
up = resample(resample(native, OUT, 8000, PRESETS["kaiser_best"]), 8000, OUT, PRESETS["torchaudio hann"])


def high_band_db(x):
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / OUT)
    return float(10 * np.log10(p[f > 4500].sum() / p.sum()))


empty = {"native_16k": high_band_db(native), "upsampled_8k": high_band_db(up)}
print(f"power above 4.5 kHz relative to the total: native {empty['native_16k']:.1f} dB, "
      f"upsampled 8 kHz {empty['upsampled_8k']:.1f} dB")

path = labkit.write_run(LAB, "response", rows, {
    "question": "Where does each parameter set put its edge, and what does it let fold back?",
    "workload": {"configuration": f"0.12 s unit tones, {len(GRID)} frequencies, target {OUT} Hz"},
    "aggregated_metrics": {"presets": summary, "resampled_twice": double, "speech_diffs": diffs,
                           "power_above_4500_hz_db": empty},
    "known_limitations": ["presets model library parameters; no library was run",
                          "run time is this NumPy code on this CPU, not a library's speed"]})
print(f"wrote {len(rows)} rows to {path}")
