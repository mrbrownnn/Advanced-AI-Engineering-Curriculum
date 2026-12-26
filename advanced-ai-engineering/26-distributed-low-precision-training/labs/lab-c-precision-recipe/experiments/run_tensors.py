"""Lab C experiment 1: what each scale policy does to four kinds of tensors. CPU emulation.

    python experiments/run_tensors.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from formats import BF16, E2M1, E4M3, E5M2, accumulate, quantize  # noqa: E402
from scaling import (DelayedScale, fake_quant, hadamard, quant_mx, quant_two_level, saturation_rate,  # noqa: E402
                     scale_for, zeroed_rate)

STEPS, SHAPE = 64, (64, 64)


def stream(kind, rng):
    for t in range(STEPS):
        x = rng.standard_t(2, SHAPE) if kind == "heavy tail" else rng.normal(size=SHAPE)
        if kind == "drift":
            x = x * 1.1 ** t
        if kind == "late outlier" and t == 40:
            x[0, 0] = 1e6
        yield x


def policies():
    """name -> (function x -> (reconstruction, saturation), scale bits per value, needs the current amax of the whole tensor)"""
    slow, quick = DelayedScale(E4M3, 16), DelayedScale(E4M3, 1)

    def lagged(d):
        def run(x):
            out, s = d.step(x)
            return out, saturation_rate(x, s, E4M3)
        return run

    def current(fmt):
        return lambda x: (fake_quant(x, scale_for(np.abs(x).max(), fmt), fmt), 0.0)

    n = SHAPE[0] * SHAPE[1]
    h = hadamard(16)
    return {
        "BF16": (lambda x: (quantize(x, BF16), 0.0), 0, False),
        "E4M3 no scale": (lambda x: (quantize(x, E4M3), saturation_rate(x, 1.0, E4M3)), 0, False),
        "E4M3 delayed 16": (lagged(slow), 32 / n, False),
        "E4M3 delayed 1": (lagged(quick), 32 / n, False),
        "E4M3 current": (current(E4M3), 32 / n, True),
        "E5M2 current": (current(E5M2), 32 / n, True),
        "E4M3 MX 32": (lambda x: (quant_mx(x, E4M3), 0.0), 8 / 32, False),
        "E2M1 current": (current(E2M1), 32 / n, True),
        "E2M1 two-level 16": (lambda x: (quant_two_level(x, E2M1), 0.0), 8 / 16 + 32 / n, True),
        "E2M1 two-level + rotation": (
            lambda x: ((quant_two_level(x.reshape(-1, 16) @ h, E2M1) @ h).reshape(SHAPE), 0.0), 8 / 16 + 32 / n, True),
    }


rows, summary = [], {}
for kind in ("normal", "heavy tail", "drift", "late outlier"):
    for name, (f, bits, whole) in policies().items():
        mine = []
        for t, x in enumerate(stream(kind, np.random.default_rng(0))):
            out, sat = f(x)
            small = np.abs(x) < 1e5         # the error on the ordinary values
            mine.append({"tensor": kind, "policy": name, "step": t, "saturated": sat, "zeroed": zeroed_rate(x, out),
                         "error": float(np.linalg.norm((out - x)[small]) / np.linalg.norm(x[small]))})
        rows += mine
        s = {"saturated_mean": float(np.mean([r["saturated"] for r in mine])),
             "zeroed_mean": float(np.mean([r["zeroed"] for r in mine])),
             "zeroed_steps": sum(r["zeroed"] > 0.5 for r in mine),
             "error_median": float(np.median([r["error"] for r in mine])),
             "error_max": max(r["error"] for r in mine), "scale_bits_per_value": bits, "needs_whole_current_tensor": whole}
        summary[f"{kind} / {name}"] = s
        print(f"{kind:13s} {name:26s} saturated {s['saturated_mean']:.2e}  zeroed {s['zeroed_mean']:.2e} "
              f"(>50% in {s['zeroed_steps']:2d} steps)  error median {s['error_median']:.4f} max {s['error_max']:.3f}  "
              f"scale bits/value {bits:.3f}")

rng = np.random.default_rng(1)
x = rng.normal(size=(64, 64)) * np.exp(2 * rng.normal(size=(64, 1)))
for fmt in (E4M3, E2M1):
    right, reused = quant_mx(x.T, fmt), quant_mx(x, fmt).T
    e = [float(np.linalg.norm(a - x.T) / np.linalg.norm(x)) for a in (right, reused)]
    z = [zeroed_rate(x.T, a) for a in (right, reused)]
    summary[f"transpose {fmt.name}"] = {"differs": float(np.mean(right != reused)), "error": e, "zeroed": z}
    print(f"{fmt.name}: quantize(x.T) and quantize(x).T differ in {np.mean(right != reused):.1%} of the elements; "
          f"errors {e[0]:.4f}, {e[1]:.4f}; zeroed {z[0]:.3f}, {z[1]:.3f}")
for name, fmt in (("float64", None), ("BF16", BF16), ("E5M2", E5M2), ("E4M3", E4M3)):
    total = accumulate([0.01] * 10000, fmt)
    summary[f"accumulator {name}"] = total
    print(f"10,000 x 0.01 in a {name} accumulator: {total:.4g}")
path = labkit.write_run(LAB, "tensors", rows, {
    "question": "Which scale policy clips, which one flushes to zero, and what does each cost?",
    "workload": {"configuration": f"{STEPS} steps of {SHAPE} synthetic tensors"},
    "aggregated_metrics": summary,
    "known_limitations": ["software emulation, no hardware behaviour or runtime",
                          "drift and outlier are injected", "rotation uses no random signs"]})
print(f"wrote {len(rows)} rows to {path}")
