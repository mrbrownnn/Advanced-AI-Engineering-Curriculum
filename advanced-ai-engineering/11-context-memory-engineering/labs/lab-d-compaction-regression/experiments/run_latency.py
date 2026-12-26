"""Lab D, part 3: three latency terms per method, hardware and load.

SIMULATION with invented constants (world.HARDWARE, world.compress_ms). Compaction runs on a
separate worker and then the model server handles requests one at a time, in arrival order.
    python experiments/run_latency.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from stages import delta_e2e, fifo_times  # noqa: E402
from world import HARDWARE, compress_ms, model_ms, poisson_arrivals  # noqa: E402

N, T_ORIGINAL = 20_000, 8000
KEEP = {"window": 0.25, "structured": 0.25, "retrieval": 0.25, "drop_words": 0.6, "summary": 0.25}


def mean(xs):
    return sum(xs) / len(xs)


rows = []
for hw in HARDWARE:
    full = model_ms(hw, T_ORIGINAL)
    for load in (0.1, 0.6, 0.9):
        arrivals = poisson_arrivals(N, full / load, seed=1)          # load = utilization without compaction
        original = mean(fifo_times(arrivals, [full] * N))
        print(f"\n{hw.name}, load {load}: original model time incl. queue {original:.0f} ms")
        for method, r in KEEP.items():
            kept = int(r * T_ORIGINAL)
            pre = compress_ms(method, hw, T_ORIGINAL, kept)
            comp = mean(fifo_times([a + pre for a in arrivals], [model_ms(hw, kept)] * N))
            d = delta_e2e(pre, comp, original)
            rows.append({"hardware": hw.name, "load": load, "method": method, "r": r, "compress_ms": pre,
                         "model_compressed_ms": comp, "model_original_ms": original, "delta_e2e_ms": d,
                         "break_even_compress_ms": original - comp})
            print(f"  {method:11s} r={r:.2f}  compress {pre:7.0f}  model {comp:6.0f}  delta {d:+8.0f}  break-even compress time {original - comp:6.0f}"
                  f"  {'faster' if d < 0 else 'SLOWER'}")
slower = [r for r in rows if r["delta_e2e_ms"] > 0]
print(f"\n{len(slower)} of {len(rows)} points use fewer tokens and are slower")
print("wrote", labkit.write_run(LAB, "latency", rows, {
    "question": "Where do fewer tokens not reduce end-to-end latency?",
    "workload": {"configuration": {"requests": N, "original_tokens": T_ORIGINAL, "retention": KEEP}},
    "aggregated_metrics": {"points": rows, "slower_points": len(slower)},
    "known_limitations": ["invented cost constants", "one FIFO server, no batching", "the compaction worker never queues"]}))
