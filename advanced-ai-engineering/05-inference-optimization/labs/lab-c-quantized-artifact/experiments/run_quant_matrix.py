"""Lab C experiment: bytes, peak memory, time, operators, and quality of several artifacts.

Bytes are real bytes of real arrays and files. Peak memory (tracemalloc) and time are
measured on this CPU with NumPy. Quality is accuracy on a synthetic classifier. None of
these is a measurement of a language model or of a GPU runtime.

    python experiments/run_quant_matrix.py
"""
import pathlib
import sys
import tempfile
import time
import tracemalloc

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from artifact import account, build, manifest_gaps, write_artifact  # noqa: E402
from quantize import dequantize, quantize, smooth, smoothing_factors  # noqa: E402
from runtime import linear  # noqa: E402
from toy_model import INPUTS, make_data, train  # noqa: E402

CONFIGS = [(8, 128), (4, 128), (4, 32), (4, 8), (4, 24)]     # (bits, group)
REPEATS = 7


def peak_bytes(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def median_ms(fn, clock=time.perf_counter):
    times = []
    for _ in range(REPEATS + 1):
        t0 = clock()
        fn()
        times.append((clock() - t0) * 1e3)
    return float(np.median(times[1:])), times


def manifest(bits, group, calibration="none: weight-only"):
    return {"model_revision": "synthetic, seed 0", "tokenizer_revision": "not applicable",
            "tensor_coverage": "one weight matrix", "encoding": f"INT{bits} symmetric",
            "granularity": f"group of {group} along inputs", "calibration": calibration,
            "clipping_and_exceptions": "max scaling, none", "accumulator_dtype": "float32",
            "packing": "row-major, low nibble first" if bits == 4 else "int8", "runtime_kernel": "see operator log",
            "supported_shapes": "see runtime.TILED", "quality_suite": "synthetic classifier accuracy",
            "numerical_tolerance": "unknown", "measurement_boundaries": "single call, one CPU thread"}


def memory_and_time():
    """A 1024 x 2048 matrix: nominal reduction against what one call needs."""
    rng = np.random.default_rng(5)
    w = rng.normal(size=(1024, 2048)).astype(np.float32)
    rows = []
    for batch in (1, 64):
        x = rng.normal(size=(batch, 2048)).astype(np.float32)
        base_ms, _ = median_ms(lambda: x @ w.T)
        base_mem = w.nbytes + peak_bytes(lambda: x @ w.T)
        for bits, group in CONFIGS:
            t0 = time.perf_counter()
            art = build(w, bits, group, manifest(bits, group))
            convert_ms = (time.perf_counter() - t0) * 1e3
            assert not manifest_gaps(art.manifest)
            log = []
            linear(art, x, log)
            with tempfile.TemporaryDirectory() as tmp:
                file_bytes = write_artifact(art, pathlib.Path(tmp) / "a.bin")
            led = account(art)
            workspace = peak_bytes(lambda: linear(art, x))
            ms, all_ms = median_ms(lambda: linear(art, x))
            row = {"part": "cost", "bits": bits, "group": group, "batch": batch, **led, "file_bytes": file_bytes,
                   "workspace_peak_bytes": workspace, "convert_ms": convert_ms, "operators": sorted(set(log)),
                   "path": "fallback" if "dequantize_full" in log else "tiled",
                   "nominal_reduction": 32 / bits, "resident_reduction": w.nbytes / led["total"],
                   "peak_reduction": base_mem / (led["total"] + workspace),
                   "time_vs_fp32": ms / base_ms, "all_ms": all_ms}
            rows.append(row)
            print(f"INT{bits} g={group:3d} batch={batch:2d} {row['path']:8s}: {led['effective_bits']:.3f} bits/weight, "
                  f"nominal x{32 / bits:.0f}, resident x{row['resident_reduction']:.2f}, "
                  f"peak x{row['peak_reduction']:.2f}, time x{row['time_vs_fp32']:.1f}")
    return rows


def activation_int8(x, clip):
    s = clip / 127
    return dequantize(quantize(x, s, 0, -128, 127), s, 0)


def quality():
    """Accuracy per arm and domain, with a paired bootstrap interval against float32."""
    w1, w2 = train()
    calib, _ = make_data(512, 77)
    clip = float(np.abs(calib).max())
    f = smoothing_factors(np.abs(calib).max(0), np.abs(w1).max(0))
    calib_s, w1_s = smooth(calib, w1, f)
    clip_s = float(np.abs(calib_s).max())
    w1_s = w1_s.astype(np.float32)

    def weight_only(bits, group):
        a, b = build(w1, bits, group), build(w2, bits, group)
        return lambda x: linear(b, np.maximum(linear(a, x), 0))

    def w8a8(first, transform, limit):
        a, b = build(first, 8, INPUTS), build(w2, 8, INPUTS)
        return lambda x: linear(b, np.maximum(linear(a, activation_int8(transform(x), limit)), 0))

    arms = {f"W{b} g={g}": weight_only(b, g) for b, g in CONFIGS}
    arms["W8A8 plain"] = w8a8(w1, lambda x: x, clip)
    arms["W8A8 smoothed"] = w8a8(w1_s, lambda x: x / f, clip_s)
    rows, rng = [], np.random.default_rng(5)
    for domain, shifted in (("calibration domain", False), ("shifted domain", True)):
        x, y = make_data(3000, 88, shifted)
        logits = np.maximum(x @ w1.T, 0) @ w2.T
        base = logits.argmax(1) == y
        print(f"{domain}: float32 accuracy {base.mean():.3f}")
        for name, fn in arms.items():
            got = fn(x)
            diff = (got.argmax(1) == y).astype(float) - base
            boot = diff[rng.integers(0, len(diff), (1000, len(diff)))].mean(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"part": "quality", "arm": name, "domain": domain, "fp32_accuracy": float(base.mean()),
                         "accuracy_change": float(diff.mean()), "ci95": [float(lo), float(hi)],
                         "logit_rmse": float(np.sqrt(np.mean((got - logits) ** 2)))})
            print(f"  {name:14s} accuracy change {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"logit RMSE {rows[-1]['logit_rmse']:.4f}")
    return rows


cost, qual = memory_and_time(), quality()
path = labkit.write_run(LAB, "quant-matrix", cost + qual, {
    "question": "How far does nominal bit reduction overpredict resident and peak memory, time, and quality?",
    "workload": {"configuration": "1024x2048 random matrix for cost; synthetic 8-class toy model for quality"},
    "aggregated_metrics": {
        "cost": {f"W{r['bits']} g={r['group']} batch={r['batch']}": {
            k: float(r[k]) for k in ("nominal_reduction", "resident_reduction", "peak_reduction", "time_vs_fp32")}
            for r in cost},
        "accuracy_change": {f"{r['arm']} / {r['domain']}": r["accuracy_change"] for r in qual}},
    "confidence": {"method": "paired bootstrap over test items", "confidence_level": 0.95,
                   "intervals": {f"{r['arm']} / {r['domain']}": r["ci95"] for r in qual}},
    "known_limitations": ["NumPy has no quantized kernel, so the time ratio is not a GPU prediction",
                          "one trained toy model and one calibration sample",
                          "no TTFT, TPOT or goodput: those need a real serving runtime"],
})
print(f"wrote {len(cost) + len(qual)} rows to {path}")
