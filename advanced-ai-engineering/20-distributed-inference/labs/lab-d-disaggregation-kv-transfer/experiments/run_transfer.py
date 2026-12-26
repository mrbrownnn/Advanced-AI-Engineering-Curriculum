"""Lab D experiment 1: KV transfer MEASURED between two local CPU processes. Not a GPU or network result.

    python experiments/run_transfer.py

Rank 0 runs a stand-in prefill (matrix products), rank 1 receives. One clock (rank 0) times everything.
"""
import pathlib
import statistics
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from link import GlooLink, run_pair  # noqa: E402
from sender import send_layerwise, send_sequential  # noqa: E402
from transfer_model import layerwise_tail, sequential_tail  # noqa: E402

LAYERS, MIB, REPS, WARMUP = 16, 2**20, 9, 2
SIZES = [4 * MIB, 16 * MIB, 64 * MIB, 256 * MIB]
WORK = (0, 2, 12)                  # matrix products per layer: none, short prefill, long prefill
MODES = {"sequential": send_sequential, "layerwise": send_layerwise}


def worker(rank):
    a, out = torch.randn(384, 384), []
    for size in SIZES:
        link = GlooLink(LAYERS, size // LAYERS)
        for work in WORK:
            def compute(i):
                for _ in range(work):
                    a @ a
            for mode, send in MODES.items():
                for k in range(WARMUP + REPS):
                    dist.barrier()
                    if rank == 1:
                        link.receive_all()
                    else:
                        r = send(compute, LAYERS, link, time.perf_counter)
                        if k >= WARMUP:
                            out.append({"bytes": size, "work": work, "mode": mode, "k": k - WARMUP, **r})
    return out


def main():
    rows = run_pair(worker)

    def median(size, work, mode, key):
        return statistics.median(r[key] for r in rows if (r["bytes"], r["work"], r["mode"]) == (size, work, mode))
    # setup and bandwidth from the sequential runs without compute; relative least squares as in Lab B.
    t = torch.tensor([median(s, 0, "sequential", "tail_s") for s in SIZES], dtype=torch.float64)
    m = torch.stack([torch.ones(len(SIZES), dtype=torch.float64), torch.tensor(SIZES, dtype=torch.float64)], 1) / t[:, None]
    setup, inverse = torch.linalg.lstsq(m, torch.ones(len(SIZES), 1, dtype=torch.float64)).solution.flatten().tolist()
    bandwidth = 1 / inverse
    print(f"MEASURED: two local CPU processes, gloo, torch {torch.__version__}, {LAYERS} layers. Not a GPU interconnect.")
    print(f"fit on sequential sends: setup {setup * 1e6:.0f} us, bandwidth {bandwidth / 1e9:.2f} GB/s")
    summary = {}
    for size in SIZES:
        for work in WORK:
            prefill = median(size, work, "layerwise", "prefill_s")
            row = {"prefill_ms": prefill * 1e3}
            for mode in MODES:
                row[f"{mode}_ms"] = median(size, work, mode, "tail_s") * 1e3
            row["sequential_model_ms"] = sequential_tail(size, bandwidth, setup) * 1e3
            row["layerwise_model_ms"] = layerwise_tail(size, bandwidth, setup, prefill, LAYERS) * 1e3
            summary[f"{size // MIB}MiB,work={work}"] = {k: round(v, 3) for k, v in row.items()}
            print(f"  {size // MIB:4d} MiB, prefill {row['prefill_ms']:6.1f} ms: tail sequential {row['sequential_ms']:7.2f} ms "
                  f"(model {row['sequential_model_ms']:7.2f}), layer-wise {row['layerwise_ms']:7.2f} ms "
                  f"(model {row['layerwise_model_ms']:7.2f})")
    path = labkit.write_run(LAB, "transfer", rows, {
        "question": "What does a transfer add after prefill, sequential and layer-wise?",
        "workload": {"evidence": "MEASURED, two local CPU processes, non-representative of GPU or network links",
                     "backend": "gloo", "torch": str(torch.__version__), "layers": LAYERS},
        "aggregated_metrics": {"setup_s": setup, "bandwidth_bytes_per_s": bandwidth, "median_tails": summary},
        "confidence": {"method": "median of 9 repetitions in one launch", "confidence_level": None, "intervals": {}},
        "known_limitations": ["one machine, one launch", "sender, receiver and transport threads share the CPU",
                              "constant buffers in place of real KV", "stand-in prefill"],
        "notes": "local CPU measurement"})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
