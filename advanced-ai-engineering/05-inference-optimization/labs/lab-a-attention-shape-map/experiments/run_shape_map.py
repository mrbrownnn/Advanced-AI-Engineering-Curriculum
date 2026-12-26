"""Lab A experiment: a shape map of modelled traffic and measured NumPy time.

Two different boundaries are reported and must not be mixed:
  * traffic_*  bytes counted by Meter: a model of slow memory with a small on-chip tile;
  * *_ms       real wall time of NumPy code on this CPU. NumPy loops are not a GPU kernel.

    python experiments/run_shape_map.py
"""
import pathlib
import statistics
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from reference import Meter, reference_attention  # noqa: E402
from tiled_attention import largest_square_tile, tiled_attention  # noqa: E402

REPEATS = 7
TOLERANCE = 1e-4   # absolute, float32, declared before running
# name, batch, q heads, kv heads, Nq, Nk, d, causal, on-chip bytes
SHAPES = [
    ("tiny decode query", 1, 4, 4, 1, 64, 64, False, 65536),
    ("decode, long cache", 1, 4, 4, 1, 2048, 64, False, 65536),
    ("prefill 128", 1, 4, 4, 128, 128, 64, True, 65536),
    ("prefill 1024", 1, 4, 4, 1024, 1024, 64, True, 65536),
    ("prefill 1024 GQA 4:1", 1, 4, 1, 1024, 1024, 64, True, 65536),
    ("prefill 1024 unmasked", 1, 4, 4, 1024, 1024, 64, False, 65536),
    ("wide head, small chip", 1, 4, 4, 1024, 1024, 256, False, 65536),
    ("head does not fit", 1, 4, 4, 256, 256, 256, False, 4096),
    ("ragged batch", 4, 4, 4, 256, 256, 64, True, 65536),
]


def timed(fn, clock=time.perf_counter):
    """(first call ms, median of later calls ms, [all later calls])."""
    ms = []
    for _ in range(REPEATS + 1):
        t0 = clock()
        fn()
        ms.append((clock() - t0) * 1e3)
    return ms[0], statistics.median(ms[1:]), ms[1:]


rows = []
rng = np.random.default_rng(5)
for name, batch, heads, kv_heads, nq, nk, d, causal, chip in SHAPES:
    q = rng.normal(size=(batch, heads, nq, d)).astype(np.float32)
    k, v = rng.normal(size=(2, batch, kv_heads, nk, d)).astype(np.float32)
    lengths = [nk, nk // 2, nk // 4, 3] if name == "ragged batch" else None
    kw = {"causal": causal, "kv_lengths": lengths}
    t = largest_square_tile(chip, d, 4)
    ref_meter, tile_meter = Meter(), Meter()
    want, _ = reference_attention(q, k, v, meter=ref_meter, **kw)

    def ref_path():
        return reference_attention(q, k, v, **kw)

    def tiled_path(meter=None):
        if t == 0:  # unsupported shape: this lab falls back to the trusted path
            return reference_attention(q, k, v, meter=meter, **kw)
        return tiled_attention(q, k, v, tile_q=t, tile_k=t, meter=meter, **kw)

    got, _ = tiled_path(tile_meter)
    ref_cold, ref_ms, ref_all = timed(ref_path)
    tile_cold, tile_ms, tile_all = timed(tiled_path)
    # Rest of a toy block: a 4x MLP on the same tokens. Gives attention a denominator.
    width = heads * d
    x = rng.normal(size=(batch * nq, width)).astype(np.float32)
    up = rng.normal(size=(width, 4 * width)).astype(np.float32)
    _, mlp_ms, _ = timed(lambda: np.maximum(x @ up, 0) @ up.T)
    row = {"shape": name, "batch": batch, "q_heads": heads, "kv_heads": kv_heads, "nq": nq, "nk": nk, "d": d,
           "causal": causal, "onchip_bytes": chip, "tile": t, "path": "tiled" if t else "fallback",
           "max_abs_error": float(np.abs(got - want).max()), "finite": bool(np.isfinite(got).all()),
           "traffic_ref_bytes": ref_meter.total, "traffic_tiled_bytes": tile_meter.total,
           "traffic_ratio": tile_meter.total / ref_meter.total,
           "ref_cold_ms": ref_cold, "ref_ms": ref_ms, "tiled_cold_ms": tile_cold, "tiled_ms": tile_ms,
           "time_ratio": tile_ms / ref_ms, "ref_all_ms": ref_all, "tiled_all_ms": tile_all,
           "attention_share": ref_ms / (ref_ms + mlp_ms)}
    assert row["finite"] and row["max_abs_error"] <= TOLERANCE, f"parity failed on {name}: {row['max_abs_error']}"
    rows.append(row)
    print(f"{name:24s} tile={t:4d} traffic x{row['traffic_ratio']:.2f}  NumPy time x{row['time_ratio']:.2f} "
          f"({ref_ms:.2f} -> {tile_ms:.2f} ms)  attention share {row['attention_share']:.0%}  "
          f"err {row['max_abs_error']:.1e}")

path = labkit.write_run(LAB, "shape-map", rows, {
    "question": "Where does tiled attention cut slow-memory traffic, and does NumPy time follow?",
    "workload": {"configuration": f"{len(SHAPES)} shapes, float32, tolerance {TOLERANCE}, {REPEATS} warm repeats"},
    "aggregated_metrics": {r["shape"]: {k: r[k] for k in ("traffic_ratio", "time_ratio", "attention_share")}
                           for r in rows},
    "confidence": {"method": "none; raw warm repeats are in raw.jsonl", "confidence_level": None, "intervals": {}},
    "known_limitations": ["traffic is a byte-count model, not a hardware counter",
                          "times are NumPy on one CPU, not a GPU attention kernel",
                          "attention share uses a toy MLP, not a model"],
})
print(f"wrote {len(rows)} rows to {path}")
