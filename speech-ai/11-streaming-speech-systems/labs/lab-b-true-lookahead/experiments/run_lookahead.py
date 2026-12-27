"""Lab B experiment 1: perturb the future and see how far back the outputs change.

    python experiments/run_lookahead.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402

from bugged_stream import StreamingEncoder  # noqa: E402
from masks import algorithmic_latency, lookahead_frames, stack_reads  # noqa: E402
from probe import change_profile, reach_before  # noqa: E402
from toy_encoder import FRAME_S, ToyEncoder  # noqa: E402

VISIBLE = 1e-3                                  # a change that could matter to a later layer
SIZE, KERNEL, FIRST = 256, 15, 192              # FIRST is a chunk boundary for every chunk size used
x = np.random.default_rng(0).standard_normal((SIZE, 8))
rows, cells = [], {}
print("reach: frames before the perturbed chunk whose outputs change by more than 1e-9. floor = L * (k // 2)")
for mode in ("causal", "chunk", "symmetric"):
    for layers in (1, 2, 4, 12):
        for chunk in (8, 16):
            for left in ((-1, 1) if layers == 4 else (-1,)):
                model = ToyEncoder(layers=layers, kernel=KERNEL, mode=mode).double()

                def encode(v):
                    with torch.no_grad():
                        return model(torch.as_tensor(v), chunk, left).numpy()

                reads = stack_reads(SIZE, layers, KERNEL, mode, chunk, left)
                row = {"conv": mode, "layers": layers, "chunk": chunk, "left_chunks": left,
                       "measured_reach": reach_before(encode, x, FIRST),
                       "visible_reach": reach_before(encode, x, FIRST, tol=VISIBLE),
                       "change_at_boundary": float(change_profile(encode, x, FIRST)[FIRST - 1]),
                       "mask_reach": FIRST - int(np.flatnonzero(reads[:, FIRST:].any(1))[0]),
                       "floor": layers * (KERNEL // 2) if mode == "symmetric" else 0,
                       "worst_lookahead_ms": 1000 * FRAME_S * int(lookahead_frames(reads)[:chunk].max())}
                rows.append(row)
                cells[f"{mode} / L={layers} / K={chunk} / left={left}"] = row
                if left == -1:
                    print(f"{mode:9s} L={layers:2d} K={chunk:2d}: measured {row['measured_reach']:3d} "
                          f"({row['measured_reach'] * FRAME_S:.2f} s)  above 1e-3 {row['visible_reach']:3d}  "
                          f"masks {row['mask_reach']:3d}  "
                          f"floor {row['floor']:2d}")

for chunk in (8, 16):
    C, A, mean = algorithmic_latency(chunk, 0, FRAME_S)
    print(f"K={chunk}: C={C:.2f} s, A={A:.2f} s, A + C/2 = {mean:.2f} s (valid only if the reach above is 0)")

chunk, model = 8, ToyEncoder(layers=3, kernel=5).double()
stream = StreamingEncoder(model, chunk)
frames = torch.as_tensor(x[:64])
gap = (torch.cat([stream.step(c) for c in frames.split(chunk)]) - model(frames, chunk)).abs().amax(1)
by_position = [float(v) for v in gap.detach().view(-1, chunk)[1:].amax(0)]
print("streaming minus masked forward, largest gap by position in the chunk:",
      " ".join(f"{v:.3f}" for v in by_position))
path = labkit.write_run(LAB, "lookahead", rows, {
    "question": "How much future does a chunk-masked encoder read, by perturbation and by mask arithmetic?",
    "workload": {"configuration": f"random toy encoders, kernel {KERNEL}, {SIZE} frames of noise"},
    "aggregated_metrics": {"cells": cells, "stream_gap_by_position": by_position},
    "known_limitations": ["untrained toy encoder; dependency, not importance, is measured"]})
print(f"wrote {len(rows)} rows to {path}")
