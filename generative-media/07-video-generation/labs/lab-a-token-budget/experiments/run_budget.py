"""Lab A experiment 1: tokens, entries, FLOPs and illustrative seconds. Arithmetic only.

    python experiments/run_budget.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from budget import (Contract, Denoiser, call_flops, crossover_tokens, lost_frames, parallel_seconds,  # noqa: E402
                    sampling_flops, score_entries, tokens, valid_frames)

RATE = 4e14            # assumed achieved FLOP/s on one GPU (Lesson GM7.4), not a measurement
STEPS, COMM = 50, (0.0, 0.002, 0.02)   # assumed seconds of communication per layer
M = Denoiser()
rows = []
for fps in (8, 16, 24):
    for height, width in ((480, 720), (720, 1280)):
        for patch in (1, 2):
            for seconds in (2, 4, 6, 8, 10, 15, 20):
                frames = valid_frames(seconds, fps, 4)
                t, s, n = tokens(frames, height, width, Contract(patch=patch))
                linear, attention = call_flops(t, s, M)
                rows.append({"fps": fps, "height": height, "width": width, "patch": patch, "seconds": seconds,
                             "frames": frames, "T": t, "S": s, "N": n, "full_entries": score_entries(t, s, "full"),
                             "factored_entries": score_entries(t, s, "factored"), "linear_flops": linear,
                             "attention_flops": attention, "attention_over_linear": attention / linear,
                             "illustrative_seconds_full": sampling_flops(t, s, M, STEPS, True) / RATE,
                             "illustrative_seconds_factored": sampling_flops(t, s, M, STEPS, True, "factored") / RATE})
print(f"crossover at N = {crossover_tokens(M):,.0f} tokens")
for r in rows:
    if r["fps"] == 8 and r["height"] == 480 and r["patch"] == 2:
        print(f"{r['seconds']:3d} s  F={r['frames']:4d} T={r['T']:3d} N={r['N']:7,d}  attention/linear "
              f"{r['attention_over_linear']:.2f}  illustrative {r['illustrative_seconds_full']:7.0f} s full, "
              f"{r['illustrative_seconds_factored']:5.0f} s factored")
lost = {f: lost_frames(f, 4) for f in range(48, 54)}
print("frames lost by a silent floor:", lost)
t, s, _ = tokens(49, 480, 720, Contract())
parallel = {f"gpus {g}, comm {c} s/layer": parallel_seconds(sampling_flops(t, s, M, STEPS, True), RATE, g,
                                                          2 * STEPS, M.layers, c)
            for g in (1, 2, 4, 8) for c in COMM}
for key, value in parallel.items():
    print(f"{key:28s} {value:6.1f} s")
path = labkit.write_run(LAB, "budget", rows, {
    "question": "How do tokens, attention entries and FLOPs follow from the clip request?",
    "workload": {"configuration": f"ct 4, cs 8, channels 16; {M}; {STEPS} steps with guidance"},
    "aggregated_metrics": {"crossover_tokens": crossover_tokens(M), "lost_frames": lost, "parallel": parallel},
    "known_limitations": ["seconds assume 400 TFLOP/s achieved and the listed communication; nothing was timed"]})
print(f"wrote {len(rows)} rows to {path}")
