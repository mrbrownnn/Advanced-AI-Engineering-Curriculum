"""Lab B experiment 1: encoder cost at 4x and 8x, infeasible counts, and the two breaks.

The manifest is synthetic: invented words, speaking rates drawn from 8-20 letters per second.

    python experiments/run_cost_feasibility.py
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
from ctc_model import TinyEncoder  # noqa: E402
from frames import (attention_score_bytes, conversion_error, encoder_frames, frames_needed,  # noqa: E402
                    is_feasible, perturbed_frames)
from peakmem import PeakMemory  # noqa: E402
from toy_speech import DIM, BpeTokenizer, CharTokenizer, lexicon  # noqa: E402

HEADS, SECONDS, BATCH = 4, 30, 2
cost = {}
for k in (4, 8):
    torch.manual_seed(0)
    model = TinyEncoder(65, k, heads=HEADS)
    x = torch.randn(BATCH, SECONDS * 100, DIM)
    model(x).sum().backward()                                # warm up; gradients exist before measuring
    with PeakMemory() as mem:
        model(x).sum().backward()
    ms = []
    for _ in range(7):
        start = time.perf_counter()
        with torch.no_grad():
            model(x)
        ms.append(1000 * (time.perf_counter() - start))
    t = encoder_frames(x.shape[1], k)
    cost[k] = {"T": t, "score_bytes_per_tensor": attention_score_bytes(BATCH, HEADS, t),
               "peak_train_bytes": mem.peak, "forward_ms_median": float(np.median(ms)), "forward_ms_all": ms}
    print(f"{k}x: T {t}, one score tensor {cost[k]['score_bytes_per_tensor'] / 1e6:.1f} MB, peak in training "
          f"{mem.peak / 1e6:.1f} MB, forward {np.median(ms):.1f} ms")
print("ratio 4x / 8x: " + ", ".join(f"{m} {cost[4][m] / cost[8][m]:.2f}" for m in
                                    ("T", "score_bytes_per_tensor", "peak_train_bytes", "forward_ms_median")))

words = lexicon(3000, seed=1)
tokenizers = {"char": CharTokenizer(), "bpe-1024": BpeTokenizer(words, 1024)}
rng = np.random.default_rng(2)
rows = []
for i in range(2000):
    text = [words[j] for j in rng.integers(0, len(words), int(rng.integers(3, 16)))]
    rate = float(rng.uniform(8, 20))
    n = int(100 * len(" ".join(text)) / rate)
    for name, tok in tokenizers.items():
        ids = tok.encode(text)
        for speed in (1.0, 1.3):
            for k in (4, 8):
                m = perturbed_frames(n, speed)
                rows.append({"utt": i, "rate": rate, "tokenizer": name, "speed": speed, "subsampling": k,
                             "T": encoder_frames(m, k), "need": frames_needed(ids), "U": len(ids),
                             "feasible": is_feasible(m, ids, k)})
slices = {"slow 8-12": (8, 12), "medium 12-16": (12, 16), "fast 16-20": (16, 20)}
infeasible = {}
for name in tokenizers:
    for speed in (1.0, 1.3):
        for k in (4, 8):
            cell = [r for r in rows if (r["tokenizer"], r["speed"], r["subsampling"]) == (name, speed, k)]
            infeasible[f"{name} / speed {speed} / {k}x"] = out = {
                "all": sum(not r["feasible"] for r in cell) / len(cell),
                **{s: float(np.mean([not r["feasible"] for r in cell if lo <= r["rate"] < hi]))
                   for s, (lo, hi) in slices.items()},
                "max_need_over_T": max(r["need"] / r["T"] for r in cell)}
            print(f"{name:9s} speed {speed} {k}x  infeasible " + "  ".join(f"{a} {b:.3f}" for a, b in out.items()))
drift = {f"{f * 0.1:.0f} s": conversion_error(f, 0.0125, 0.01, 8) for f in (0, 100, 600, 3000)}
print("reported minus true time when the hop became 12.5 ms and the code still says 10 ms:", drift)
print("wrote", labkit.write_run(LAB, "cost-feasibility", rows, {
    "question": "What do 4x and 8x subsampling cost, and which utterances have no CTC path?",
    "workload": {"configuration": f"cost: batch {BATCH}, {SECONDS} s, one block, d 64, {HEADS} heads; "
                                  "manifest: 2000 synthetic utterances"},
    "aggregated_metrics": {"cost": cost, "infeasible_share": infeasible, "hop_drift_s": drift},
    "known_limitations": ["one attention block; a deep encoder has another mix of costs",
                          "wall time on a shared CPU", "invented words: token rates are not those of a language"]}))
