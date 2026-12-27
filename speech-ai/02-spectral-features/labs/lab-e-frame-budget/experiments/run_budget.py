"""Lab E experiment 1: positions and MEASURED self-attention time against hop and stem stride.

One attention layer in torch on one CPU thread, written out so that nothing is skipped.
The times are wall clock on your machine.

    python experiments/run_budget.py
"""
import pathlib
import sys
import time

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from budget import attention_ratio, frames, positions, samples_per_position  # noqa: E402

WIDTH, HEADS, REPEATS, SECONDS = 128, 2, 7, 30
torch.set_num_threads(1)
torch.manual_seed(0)
proj = torch.nn.Linear(WIDTH, 3 * WIDTH)


@torch.no_grad()
def attention(x):
    q, k, v = proj(x).view(len(x), 3, HEADS, WIDTH // HEADS).permute(1, 2, 0, 3)
    weights = torch.softmax(q @ k.transpose(1, 2) / (WIDTH // HEADS) ** 0.5, dim=-1)
    return weights @ v


grid = [(hop, stride) for hop in (80, 160, 320) for stride in (2, 4, 8)]
sizes = {cell: positions(frames(SECONDS, cell[0]), cell[1]) for cell in grid}
rows, times = [], {n: [] for n in sorted(set(sizes.values()))}
for repeat in range(REPEATS + 1):                      # sizes are interleaved; the first round is warm-up
    for n in times:
        x = torch.randn(n, WIDTH)
        start = time.perf_counter()
        attention(x)
        ms = 1000 * (time.perf_counter() - start)
        rows.append({"positions": n, "repeat": repeat, "warmup": repeat == 0, "ms": ms})
        if repeat:
            times[n].append(ms)
median = {n: float(np.median(v)) for n, v in times.items()}
ref = sizes[160, 2]
print(f"{'hop':>4s}{'stride':>7s}{'frames':>8s}{'positions':>10s}{'samples/pos':>12s}{'ms/layer':>10s}"
      f"{'ratio':>7s}{'predicted':>10s}")
table = {}
for hop, stride in grid:
    n = sizes[hop, stride]
    table[f"hop {hop}, stride {stride}"] = {
        "frames": frames(SECONDS, hop), "positions": n, "samples_per_position": samples_per_position(hop, stride),
        "ms_median": median[n], "ratio_measured": median[n] / median[ref], "ratio_predicted": attention_ratio(n, ref)}
    r = table[f"hop {hop}, stride {stride}"]
    print(f"{hop:4d}{stride:7d}{r['frames']:8d}{n:10d}{r['samples_per_position']:12d}{r['ms_median']:10.2f}"
          f"{r['ratio_measured']:7.2f}{r['ratio_predicted']:10.2f}")
path = labkit.write_run(LAB, "budget", rows, {
    "question": "Does half the hop cost four times the attention time at 30 s?",
    "workload": {"configuration": f"{SECONDS} s; one layer, width {WIDTH}, {HEADS} heads, one CPU thread"},
    "aggregated_metrics": {"table": table},
    "confidence": {"method": f"median of {REPEATS} interleaved repeats", "confidence_level": None, "intervals": {}},
    "known_limitations": ["plain matrix attention on CPU; no fused kernel, no feed-forward layers, no batch"]})
print(f"wrote {len(rows)} rows to {path}")
