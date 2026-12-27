"""Lab B experiment 1: SQNR against the formula, and what dither does to the error spectrum.

    python experiments/run_sqnr.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from quantize import flatness, noise_floor_dbfs, quantize, sqnr_db, sqnr_formula_db, step  # noqa: E402
from signals import db, rms, tone  # noqa: E402

FS, FREQ = 48000, 997
rows = []


def line(e, k):
    """Level of harmonic k of the tone inside the error, dB relative to the total error RMS."""
    n = np.arange(len(e))
    amp = 2 * abs(np.mean(e * np.exp(-2j * np.pi * k * FREQ * n / FS)))
    return db(amp / np.sqrt(2) / rms(e)) if rms(e) else float("nan")


for bits in (8, 12, 16):
    for label, amp in (("1", 1.0), ("1 - q", 1 - step(bits))):
        x = tone(FREQ, FS, 4.0, amp)
        y = quantize(x, bits)
        r = {"part": "full scale", "bits": bits, "amplitude": label, "sqnr_db": sqnr_db(x, y),
             "formula_db": sqnr_formula_db(bits), "saturated_fraction": float(np.mean(x > 1 - step(bits) / 2))}
        r["gap_db"] = r["sqnr_db"] - r["formula_db"]
        rows.append(r)
        print(f"{bits:2d} bits, amplitude {label:5s}  SQNR {r['sqnr_db']:6.2f} dB  formula {r['formula_db']:6.2f}  "
              f"gap {r['gap_db']:+.2f} dB  saturated {100 * r['saturated_fraction']:.2f} %")

print("\n16 bits, level sweep")
for level in (0, -20, -40, -60, -70, -80, -90, -100):
    for dither in (None, "rpdf", "tpdf"):
        x = tone(FREQ, FS, 4.0, 10 ** (level / 20) * (1 - step(16)))
        e = quantize(x, 16, dither, np.random.default_rng(0)) - x
        r = {"part": "level", "bits": 16, "peak_dbfs": level, "dither": dither, "sqnr_db": sqnr_db(x, x + e),
             "error_dbfs": db(rms(e)), "model_dbfs": noise_floor_dbfs(16, dither), "flatness": flatness(e),
             "harmonic_1_db": line(e, 1), "harmonic_3_db": line(e, 3), "harmonic_5_db": line(e, 5)}
        rows.append(r)
        print(f"peak {level:4d} dBFS  {str(dither):5s} SQNR {r['sqnr_db']:6.2f} dB  error {r['error_dbfs']:7.2f} dBFS "
              f"(model {r['model_dbfs']:7.2f})  flatness {r['flatness']:.3f}  "
              f"lines 1/3/5: {r['harmonic_1_db']:6.1f} {r['harmonic_3_db']:6.1f} {r['harmonic_5_db']:6.1f} dB")

path = labkit.write_run(LAB, "sqnr", rows, {
    "question": "When does the uniform-error model predict the measured noise?",
    "workload": {"configuration": f"{FREQ} Hz sine, {FS} Hz, 4 s"},
    "aggregated_metrics": {"full_scale_gap_db": {f"{r['bits']} bits, amplitude {r['amplitude']}": r["gap_db"]
                                                  for r in rows if r["part"] == "full scale"}},
    "known_limitations": ["one frequency; a tone whose period divides the sample count behaves worse"]})
print(f"wrote {len(rows)} rows to {path}")
