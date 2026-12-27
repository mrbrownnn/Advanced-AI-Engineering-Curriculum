"""Lab E experiment 1: frame rate against crop length, on a small codec over log-mel frames.

    python experiments/run_crops.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-vq-rvq-fsq")
import torch  # noqa: E402
from crop_codec import train_on_crops  # noqa: E402
from frames import crop_frames, matched_crop  # noqa: E402
from synth import PHONES, corpus, speakers  # noqa: E402

FIXED, SEEDS = 0.38, (0, 1)
K = crop_frames(FIXED, 50)
data = {s: corpus("clean", 32, seconds=3.2, seed=s, voices=speakers(8)) for s in (1, 2)}
mel = {s: np.stack([u.mel for u in utts]) for s, utts in data.items()}
mean, std = mel[1].mean((0, 1)), mel[1].std()
x, y = (torch.tensor((mel[s] - mean) / std, dtype=torch.float32) for s in (1, 2))
phones = {s: np.concatenate([u.phones for u in data[s]]) for s in (1, 2)}

# A linear recogniser on original frames. Its error on reconstructions stands in for WER.
flat = lambda t: np.hstack([t.reshape(-1, 40).numpy(), np.ones((t.shape[0] * t.shape[1], 1))])
weights = np.linalg.solve(flat(x).T @ flat(x) + np.eye(41), flat(x).T @ np.eye(len(PHONES))[phones[1]])
phone_error = lambda t: float(np.mean((flat(t) @ weights).argmax(1) != phones[2]))
print(f"phone error of the recogniser on original held-out mel: {phone_error(y):.3f}")

settings = [(rate, FIXED, 7) for rate in (50, 12.5, 6.25)]
settings += [(rate, matched_crop(K, rate), 7) for rate in (12.5, 6.25)]
settings += [(rate, FIXED, 1) for rate in (12.5, 6.25)] + [(rate, matched_crop(K, rate), 1) for rate in (12.5, 6.25)]
rows, summary = [], {}
for rate, seconds, kernel in settings:
    frames = crop_frames(seconds, rate)
    runs = []
    for seed in SEEDS:
        codec = train_on_crops(x, rate, frames, kernel, seed=seed)
        with torch.no_grad():
            whole = codec(y)
            cut = y[:, :frames * codec.pool]
            on_crop = codec(cut)
        runs.append({"rate_hz": rate, "crop_s": seconds, "crop_frames": frames, "kernel": kernel, "seed": seed,
                     "rmse_db_whole": float(((whole - y) ** 2).mean() ** 0.5) * std,
                     "rmse_db_on_a_crop": float(((on_crop - cut) ** 2).mean() ** 0.5) * std,
                     "phone_error": phone_error(whole)})
    rows += runs
    key = f"{rate} Hz, crop {seconds:.2f} s, kernel {kernel}"
    summary[key] = {k: float(np.mean([r[k] for r in runs])) for k in ("rmse_db_whole", "rmse_db_on_a_crop", "phone_error")}
    summary[key]["seed_range_db"] = float(np.ptp([r["rmse_db_whole"] for r in runs]))
    s = summary[key]
    print(f"{rate:5} Hz  crop {seconds:.2f} s = {frames:2d} frames  decoder kernel {kernel}: RMSE whole file {s['rmse_db_whole']:5.2f} dB "
          f"(seed range {s['seed_range_db']:.2f}), on a training-length crop {s['rmse_db_on_a_crop']:5.2f} dB, phone error {s['phone_error']:.3f}")
path = labkit.write_run(LAB, "crops", rows, {
    "question": "Is the loss at a low frame rate due to the rate or to the crop length?",
    "workload": {"configuration": "FSQ codec over log-mel, same nominal bitrate and same audio per step at every rate, 300 steps"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy codec over log-mel frames; no waveform, no adversarial loss, no ASR model",
                          "phone error of a linear recogniser stands in for WER", "two seeds"]})
print(f"wrote {len(rows)} rows to {path}")
