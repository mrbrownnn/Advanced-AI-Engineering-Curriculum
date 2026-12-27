"""Lab B experiment 1: resolution of the banks on the FFT grid, and what a wrong bank does.

    python experiments/run_banks.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from banks import bank_stats, filter_bank  # noqa: E402
from signals import utterance  # noqa: E402

rows = []
print(f"{'scale':8s}{'n_fft':>6s}{'fmin':>5s}{'n_mels':>7s}{'min peak':>10s}{'empty':>6s}{'one bin':>8s}{'<1 kHz':>7s}")
for scale in ("slaney", "htk", "kaldi"):
    for n_fft in (400, 512):
        for fmin in (0.0, 20.0):
            for n_mels in (23, 80, 128, 256):
                s = bank_stats(n_mels, n_fft, scale=scale, fmin=fmin)
                rows.append({"part": "resolution", "scale": scale, "n_fft": n_fft, "fmin": fmin, "n_mels": n_mels, **s})
                print(f"{scale:8s}{n_fft:6d}{fmin:5.0f}{n_mels:7d}{s['min_peak']:10.3f}{s['empty']:6d}"
                      f"{s['single_bin']:8d}{s['below_1k']:7d}")

# A plain power spectrum is enough here: 40 frames of one synthetic utterance.
x = utterance(5)[0][:40 * 400].reshape(40, 400)
power = np.abs(np.fft.rfft(x * np.hanning(401)[:400], axis=1)) ** 2
print("\nswap one field of the 80-bin Slaney bank: largest weight difference, and change in log10 mel energy")
base = filter_bank(80, 400)
log_base = np.log10(np.maximum(base @ power.T, 1e-10))
SWAPS = {"scale htk": {"scale": "htk"}, "norm none": {"norm": None}, "fmin 20": {"fmin": 20.0},
         "fmax 7600": {"fmax": 7600.0}, "sides straight in mels": {"axis": "mel"},
         "htk and norm none": {"scale": "htk", "norm": None}}
swaps = {}
for name, change in SWAPS.items():
    bank = filter_bank(80, 400, **change)
    delta = np.log10(np.maximum(bank @ power.T, 1e-10)) - log_base
    ripple = delta - delta.mean(axis=1, keepdims=True)     # what a fixed gain per channel cannot explain
    swaps[name] = {"max_weight_difference": float(np.abs(bank - base).max()),
                   "mean_abs_log10_change": float(np.abs(delta).mean()),
                   "after_removing_channel_offsets": float(np.abs(ripple).mean())}
    rows.append({"part": "swap", "swap": name, **swaps[name]})
    print(f"{name:24s} weights {swaps[name]['max_weight_difference']:.4f}   log10 {swaps[name]['mean_abs_log10_change']:.3f}"
          f"   without per-channel offsets {swaps[name]['after_removing_channel_offsets']:.3f}")
path = labkit.write_run(LAB, "banks", rows, {
    "question": "Which banks can the FFT grid resolve, and which field changes the features most?",
    "workload": {"configuration": "16 kHz; one synthetic utterance for the swap table"},
    "aggregated_metrics": {"swaps": swaps},
    "known_limitations": ["no library matrix was read; see compare_libraries.py"]})
print(f"wrote {len(rows)} rows to {path}")
