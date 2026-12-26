"""Lab B experiment 1: MEASURED on local CPU processes over Gloo. Not a GPU interconnect result.

    python experiments/run_measured.py              # 2 ranks
    python experiments/run_measured.py --ranks 4    # needs 4 free cores

One pair of processes measures all-reduce time against size, then runs tensor-parallel decode
steps. The fit from the first part predicts the communication time in the second.
"""
import argparse
import pathlib
import statistics
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402

from collective_model import all_reduce_time, fit_all_reduce, message_bytes  # noqa: E402
from comm import run_processes  # noqa: E402
from measure import collective_time, time_op  # noqa: E402
from toy_model import ParallelModel, Shape, full_step, make_weights  # noqa: E402

SIZES = [2**k for k in range(14, 27, 2)]       # 16 KiB .. 64 MiB
SHAPE = Shape(layers=4, d_model=1024, query_heads=16, kv_heads=8, mlp=4096, past=64, batch=64)
STEPS, WARMUP = 12, 3


def reps_for(size):
    return 40 if size <= 2**20 else 10


def worker(group):
    clock, out = time.perf_counter, {"sweep": {}}
    step_bytes = message_bytes(SHAPE.batch, SHAPE.d_model, 4)
    for size in SIZES + [step_bytes]:
        buf = torch.zeros(size // 4)
        out["sweep"][size] = time_op(lambda: torch.distributed.all_reduce(buf), group.barrier, clock,
                                     reps_for(size), 5)
    weights = make_weights(SHAPE, seed=1, dtype=torch.float32)
    x = torch.randn(SHAPE.batch, SHAPE.d_model, generator=torch.Generator().manual_seed(2))
    model = ParallelModel(SHAPE, weights, group)
    for align in (False, True):
        group.align, steps, comm = align, [], []
        for _ in range(WARMUP + STEPS):
            group.log.clear()
            group.barrier()
            start = clock()
            y = model.step(x)
            steps.append(clock() - start)
            comm.append(sum(sec for _, _, sec in group.log))
        out["aligned" if align else "plain"] = {"step": steps[WARMUP:], "comm": comm[WARMUP:]}
    out["calls"] = [(op, size) for op, size, _ in group.log]
    group.barrier()
    if group.rank == 0:                         # the other ranks wait, so one core is busy
        single = []
        for _ in range(WARMUP + STEPS):
            start = clock()
            want = full_step(SHAPE, weights, x)
            single.append(clock() - start)
        out["single"] = single[WARMUP:]
        out["parity_max_abs"] = (y - want).abs().max().item()
        out["parity_max_rel"] = ((y - want).norm() / want.norm()).item()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranks", type=int, default=2)
    n = parser.parse_args().ranks
    ranks = run_processes(n, worker)
    print(f"MEASURED on {n} local CPU processes, backend gloo, torch {torch.__version__}. Not representative of GPUs.")
    measured = {s: collective_time([r["sweep"][s] for r in ranks]) for s in ranks[0]["sweep"]}
    alpha, b = fit_all_reduce(SIZES, [measured[s] for s in SIZES], n)
    print(f"fit: alpha {alpha * 1e6:.0f} us, B_bus {b / 1e9:.2f} GB/s")
    rows = []
    for s in SIZES:
        t, m = measured[s], all_reduce_time(s, n, alpha, b)
        rows.append({"part": "sweep", "bytes": s, "median_s": t, "fit_s": m, "per_rank_s": [r["sweep"][s] for r in ranks]})
        print(f"  {s / 1024:8.0f} KiB  measured {t * 1e6:9.0f} us  fit {m * 1e6:9.0f} us  ({m / t - 1:+.0%})  "
              f"measured / alpha {t / alpha:6.2f}")
    size = message_bytes(SHAPE.batch, SHAPE.d_model, 4)
    assert ranks[0]["calls"] == [("all_reduce", size)] * (2 * SHAPE.layers)
    predicted = 2 * SHAPE.layers * all_reduce_time(size, n, alpha, b)
    direct = 2 * SHAPE.layers * measured[size]
    step = {}
    for mode in ("plain", "aligned"):
        for r, out in enumerate(ranks):
            rows += [{"part": "step", "mode": mode, "rank": r, "k": k, "step_s": a, "comm_s": c}
                     for k, (a, c) in enumerate(zip(out[mode]["step"], out[mode]["comm"]))]
        step[mode] = {"step_s": collective_time([o[mode]["step"] for o in ranks]),
                      "comm_s": collective_time([o[mode]["comm"] for o in ranks])}
    single = statistics.median(ranks[0]["single"])
    print(f"step: {2 * SHAPE.layers} all-reduces of {size // 1024} KiB. Predicted communication: fit {predicted * 1e3:.2f} ms, "
          f"from the {size // 1024} KiB timing {direct * 1e3:.2f} ms")
    for mode, v in step.items():
        print(f"  {mode:8s} step {v['step_s'] * 1e3:7.2f} ms  communication {v['comm_s'] * 1e3:6.2f} ms "
              f"({v['comm_s'] / v['step_s']:.0%})  fit prediction off by {predicted / v['comm_s'] - 1:+.0%}")
    speedup = single / step["plain"]["step_s"]
    print(f"  single rank {single * 1e3:.2f} ms, speedup {speedup:.2f} on {n} ranks, "
          f"parity max abs {ranks[0]['parity_max_abs']:.2g}, relative {ranks[0]['parity_max_rel']:.2g} (float32)")
    path = labkit.write_run(LAB, f"measured-{n}ranks", rows, {
        "question": "Do alpha and B_bus from a sweep predict communication time inside a tensor-parallel step?",
        "workload": {"evidence": "MEASURED, local CPU processes, non-representative of GPU links", "backend": "gloo",
                     "ranks": n, "torch": str(torch.__version__), "shape": vars(SHAPE), "dtype": "float32"},
        "aggregated_metrics": {"alpha_s": alpha, "b_bus_bytes_per_s": b, "median_s_by_bytes": measured,
                               "predicted_comm_s": predicted, "direct_comm_s": direct, "step": step, "single_rank_s": single,
                               "speedup": speedup, "parity_max_abs": ranks[0]["parity_max_abs"]},
        "confidence": {"method": "median over repetitions of the slowest rank; one process launch",
                       "confidence_level": None, "intervals": {}},
        "known_limitations": ["one machine, one launch; run-to-run spread is not covered", "other load on the machine is not controlled",
                              "Gloo over local sockets, not NCCL", "random weights, one layer shape"],
        "notes": "local CPU measurement"})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
