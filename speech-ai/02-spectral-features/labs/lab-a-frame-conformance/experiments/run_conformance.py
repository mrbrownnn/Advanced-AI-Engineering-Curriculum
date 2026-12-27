"""Lab A: predicted and observed frame counts, edge frames, and grids.

    python experiments/run_conformance.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from framing import edge_frames, frame_centers, frame_count, power_spectrogram, split_diff, window  # noqa: E402
from signals import SR, loud_onset, noise, tone, utterance  # noqa: E402

N, H = 400, 160
torch.set_num_threads(1)
w = window(N, "hann_periodic")
tw = torch.from_numpy(w)


def torch_power(x, mode):
    out = torch.stft(torch.from_numpy(x), N, H, window=tw, center=True, pad_mode=mode, return_complex=True)
    return out.abs().numpy() ** 2


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-10))


KINDS = {"tone": lambda n: tone(440, n), "noise": lambda n: noise(n), "loud onset": lambda n: loud_onset(n),
         "words": lambda n: np.resize(utterance(1, 30)[0], n)}
rows = []
print(f"{'clip':12s}{'samples':>8s}{'center':>7s}{'snip':>6s}  predicted edges     changed frames      "
      f"edge dB  edge/peak  interior dB  vs torch")
for length in (300, 399, 400, 4_800, 16_000, 16_050, 116_800):
    for kind, make in KINDS.items():
        x = make(length)
        predicted = edge_frames(length, N, H)
        # The zero/reflect pair comes from torch, so the test of the hypothesis does not rest on your code.
        zeros, reflect = torch_power(x, "constant"), torch_power(x, "reflect")
        d = split_diff(db(zeros), db(reflect), predicted)
        share = split_diff(zeros, reflect, predicted)["edge"] / max(zeros.max(), reflect.max())
        mine = max(np.abs(power_spectrogram(x, w, H, pad_mode=m) - t).max() / t.max()
                   for m, t in (("zeros", zeros), ("reflect", reflect)))
        snip = power_spectrogram(x, w, H, "snip").shape[1]
        rows.append({"kind": kind, "samples": length, "center_frames": zeros.shape[1],
                     "center_predicted": frame_count(length, N, H, "center"), "snip_frames": snip,
                     "predicted_edges": predicted, "changed": d["changed"], "edge_db": d["edge"], "edge_power_over_peak": float(share),
                     "interior_db": d["interior"], "relative_error_vs_torch": float(mine)})
        print(f"{kind:12s}{length:8d}{zeros.shape[1]:7d}{snip:6d}  {str(predicted):20s}{str(d['changed']):20s}"
              f"{d['edge']:7.1f}{share:11.3f}{d['interior']:12.2g}{mine:11.1e}")

L = 116_800
center = frame_centers(frame_count(L, N, H, "center"), N, H, "center")
snip = frame_centers(frame_count(L, N, H, "snip"), N, H, "snip")
nearest = float(np.abs(snip[:, None] - center[None]).min())
print(f"grid: snip frame 0 is centred at {snip[0]} samples ({1000 * snip[0] / SR} ms), "
      f"{snip[0] / H} centered frames in; the closest pair of centres is {nearest:.0f} samples apart")
path = labkit.write_run(LAB, "conformance", rows, {
    "question": "Does the pad mode change exactly the predicted edge frames and nothing else?",
    "workload": {"configuration": "synthetic clips at 16 kHz, n_fft 400, hop 160, periodic Hann"},
    "aggregated_metrics": {
        "all_counts_as_predicted": all(r["center_frames"] == r["center_predicted"] for r in rows),
        "all_changed_as_predicted": all(r["changed"] == r["predicted_edges"] for r in rows),
        "max_interior_db": max(r["interior_db"] for r in rows), "closest_grid_distance_samples": nearest},
    "known_limitations": ["librosa and Kaldi were not run: zero padding and snip framing follow Lesson 2.2"]})
print(f"wrote {len(rows)} rows to {path}")
