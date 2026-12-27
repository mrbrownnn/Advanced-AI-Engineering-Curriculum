"""Lab D: offline RTF, time to first audio, and what chunk edges cost. Times are REAL on this CPU.

    python experiments/run_latency.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from models import HOP, SAMPLE_RATE, build, features  # noqa: E402
from streaming import algorithmic_floor, chunk_plan, edge_error, stream  # noqa: E402
from timing import nearest_rank, playback_gaps, ready_times, rtf, time_calls  # noqa: E402

torch.set_num_threads(1)
clock, FRAMES, LEFT, REPEATS = time.perf_counter, 172, 8, 20            # 172 frames = 2.0 s
MODELS = {"time-domain small": ("time-domain", 32), "time-domain large": ("time-domain", 384),
          "Fourier small": ("Fourier", 64), "Fourier large": ("Fourier", 1024),
          "time-domain huge": ("time-domain", 1536)}
mel, rows, offline = features(FRAMES), [], {}

# Offline. The very first call of the process is kept, for BREAK.
vocoders = {name: build(*spec) for name, spec in MODELS.items()}
for name, vocoder in vocoders.items():
    warm, times = time_calls(lambda: vocoder(mel), clock, 3, 10)
    factors = [rtf(t, FRAMES * HOP, SAMPLE_RATE) for t in times]
    by_length = {n: rtf(nearest_rank(time_calls(lambda: vocoder(features(n)), clock, 1, 5)[1], 0.5), n * HOP, SAMPLE_RATE)
                 for n in (16, 64, 344)}
    offline[name] = {"rtf_p50": nearest_rank(factors, 0.5), "rtf_p95": nearest_rank(factors, 0.95),
                     "first_call_over_p50": warm[0] / nearest_rank(times, 0.5),
                     "mean_rtf_first_call_included": rtf(np.mean(warm[:1] + times), FRAMES * HOP, SAMPLE_RATE),
                     "rtf_p50_by_frames": by_length}
    rows.append({"kind": "offline", "model": name, "warmup_s": warm, "times_s": times})
    print(f"{name:18s} RTF p50 {offline[name]['rtf_p50']:.4f} p95 {offline[name]['rtf_p95']:.4f}  first call x"
          f"{offline[name]['first_call_over_p50']:.1f}  RTF by frames "
          + " ".join(f"{n}: {v:.4f}" for n, v in by_length.items()))

for name in ("time-domain small", "Fourier small"):                   # threads and precision, offline
    for threads, dtype in ((1, torch.float64), (2, torch.float32)):
        torch.set_num_threads(threads)
        run = build(*MODELS[name], dtype)
        p50 = rtf(nearest_rank(time_calls(lambda: run(mel), clock, 3, 10)[1], 0.5), FRAMES * HOP, SAMPLE_RATE)
        offline[name][f"rtf_p50_{threads}_threads_{str(dtype)[6:]}"] = p50
        print(f"{name:18s} {threads} thread(s), {str(dtype)[6:]}: RTF p50 {p50:.4f}")
torch.set_num_threads(1)

first_audio = {}
for name, vocoder in vocoders.items():
    for chunk in (4, 8, 16, 32):
        for lookahead in (0, 2, 8):
            plan = chunk_plan(FRAMES, chunk, LEFT, lookahead)[:6]
            delays, gaps = [], []
            for _ in range(REPEATS if "huge" not in name else 3):
                source, cost = stream(vocoder, mel, plan, HOP), []
                for _ in plan:
                    start = clock()
                    next(source)
                    cost.append(clock() - start)
                ready = ready_times(plan, cost, HOP, SAMPLE_RATE)
                delays.append(ready[0])
                gaps.append(max(playback_gaps(plan, ready, HOP, SAMPLE_RATE)))
            floor = algorithmic_floor(chunk, lookahead, HOP, SAMPLE_RATE)
            cell = {"floor_ms": 1e3 * floor, "p50_ms": 1e3 * nearest_rank(delays, 0.5),
                    "p95_ms": 1e3 * nearest_rank(delays, 0.95), "largest_gap_p95_ms": 1e3 * nearest_rank(gaps, 0.95)}
            cell["floor_share"] = cell["floor_ms"] / cell["p50_ms"]
            first_audio[f"{name} / C={chunk} / L={lookahead}"] = cell
            rows.append({"kind": "first_audio", "model": name, "chunk": chunk, "lookahead": lookahead,
                         "delays_s": delays, **cell})
    for chunk in (4, 32):
        c = first_audio[f"{name} / C={chunk} / L=2"]
        print(f"{name:18s} C={chunk:2d} L=2 floor {c['floor_ms']:6.1f} ms  first audio p50 {c['p50_ms']:6.1f} "
              f"p95 {c['p95_ms']:6.1f} ms  floor share {c['floor_share']:.2f}  largest gap p95 {c['largest_gap_p95_ms']:.2f} ms")

cells = [r for r in rows if r["kind"] == "first_audio"]
speed = [offline[r["model"]]["rtf_p50"] for r in cells]
rank = {"offline RTF": float(spearmanr(speed, [r["p50_ms"] for r in cells])[0]),
        "floor": float(spearmanr([r["floor_ms"] for r in cells], [r["p50_ms"] for r in cells])[0])}
fixed = [spearmanr([offline[r["model"]]["rtf_p50"] for r in cells if (r["chunk"], r["lookahead"]) == key],
                   [r["p50_ms"] for r in cells if (r["chunk"], r["lookahead"]) == key])[0]
         for key in {(r["chunk"], r["lookahead"]) for r in cells}]
rank["offline RTF, at fixed C and L (mean)"] = float(np.mean(fixed))
least = {name: min(r["floor_share"] for r in cells if r["model"] == name) for name in MODELS}
print("rank correlation with first-audio p50:", {k: round(v, 3) for k, v in rank.items()})
print("smallest floor share per model:", {k: round(v, 2) for k, v in least.items()})

edges = {}
for name in ("time-domain small", "Fourier small"):
    whole = vocoders[name](mel).numpy()
    for left, lookahead in ((0, 0), (8, 0), (0, 8), (8, 1), (8, 2), (8, 4), (8, 8)):
        plan = chunk_plan(FRAMES, 8, left, lookahead)
        joined = torch.cat(list(stream(vocoders[name], mel, plan, HOP))).numpy()
        e = edges[f"{name} / left {left} / L={lookahead}"] = edge_error(whole, joined, plan, HOP)
        rows.append({"kind": "edge", "model": name, "left": left, "lookahead": lookahead, **e})
        print(f"{name:18s} C=8 left={left} L={lookahead}: error at edges {e['edge']:.2e}, elsewhere {e['inside']:.2e} (x RMS)")

path = labkit.write_run(LAB, "latency", rows, {
    "question": "Does offline RTF predict time to first audio, and what does chunking do at the edges?",
    "workload": {"configuration": f"untrained networks {MODELS}, {FRAMES} frames, left context {LEFT}, batch 1, "
                                  "float32, 1 thread unless named"},
    "aggregated_metrics": {"offline": offline, "first_audio": first_audio, "rank_correlation": rank,
                           "smallest_floor_share": least, "edge_error": edges},
    "confidence": {"method": "nearest-rank quantiles over 20 repeats (3 for the huge model)", "confidence_level": None, "intervals": {}},
    "known_limitations": ["frames arrive exactly in real time (simulated)", "shared CPU, wall-clock noise",
                          "untrained networks: timing and edge errors only, no quality"]})
print(f"wrote {len(rows)} rows to {path}")
