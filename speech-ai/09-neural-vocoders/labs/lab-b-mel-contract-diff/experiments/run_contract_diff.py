"""Lab B: cross-convention diffs, then one field at a time.

    python experiments/run_contract_diff.py
"""
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402

from contract import BIGVGAN_V2, HIFIGAN_V1, VOCOS  # noqa: E402
from diff import band_diff, field_diff, verdict  # noqa: E402
from voices import speakers, utterance  # noqa: E402

# "torchaudio style" = HTK scale, no norm (the defaults Lesson 9.5 lists), on the other contract's fields.
TA = {"scale": "htk", "norm": None}
PAIRS = {
    "HiFi-GAN vs torchaudio style, power 1": (HIFIGAN_V1, replace(HIFIGAN_V1, **TA)),
    "HiFi-GAN vs torchaudio style, power 2": (HIFIGAN_V1, replace(HIFIGAN_V1, **TA, power=2.0)),
    "BigVGAN vs torchaudio style, power 1": (BIGVGAN_V2, replace(BIGVGAN_V2, **TA)),
    "HiFi-GAN vs Vocos cut to 80 bands, 22 kHz": (HIFIGAN_V1, replace(VOCOS, sample_rate=22050, n_mels=80)),
    "HiFi-GAN vs BigVGAN (same library)": (HIFIGAN_V1, BIGVGAN_V2),
    "HiFi-GAN vs Vocos": (HIFIGAN_V1, VOCOS)}
SINGLE = {"sample_rate": 24000, "n_fft": 2048, "hop": 240, "window": ("hann", 800), "padding": "center",
          "n_mels": 100, "f_min": 30.0, "f_max": None, "scale": "htk", "norm": None, "power": 2.0,
          "log_floor": 1e-7}
people = speakers(6)
clips = [utterance(p, seed=i, style=("read", "expressive", "singing")[i % 3])[0] for i, p in enumerate(people)]

rows = []


def summarize(group, name, a, b):
    reports = [band_diff(x, a, b) for x in clips]
    s = {"fields": {k: [str(v) for v in pair] for k, pair in field_diff(a, b).items()},
         "shapes": [reports[0]["shape_a"], reports[0]["shape_b"]], "verdict": verdict(reports[0], 0.1)}
    if reports[0]["comparable"]:
        per_band = {k: np.mean([r[k] for r in reports], axis=0) for k in ("mean_abs", "offset", "residual")}
        s |= {"bands_mean_abs_over_1_nat": int((per_band["mean_abs"] > 1).sum()), "bands": len(per_band["offset"]),
              "median_band_mean_abs": np.median(per_band["mean_abs"]), "max_band_mean_abs": per_band["mean_abs"].max(),
              "worst_single_value": max(r["max_abs"].max() for r in reports),
              "median_band_residual": np.median(per_band["residual"]),
              "filterbank_max_abs": reports[0]["filterbank_max_abs"]}
        rows.extend({"group": group, "name": name, "band": j, **{k: v[j] for k, v in per_band.items()},
                     "centre_ratio": reports[0]["centre_ratio"][j]} for j in range(s["bands"]))
        print(f"{name:44s} {s['verdict']:6s} >1 nat in {s['bands_mean_abs_over_1_nat']:2d}/{s['bands']} bands  "
              f"median {s['median_band_mean_abs']:5.2f}  max {s['max_band_mean_abs']:5.2f}  "
              f"worst value {s['worst_single_value']:5.2f}  median after offset removal {s['median_band_residual']:.2f}")
    else:
        rows.append({"group": group, "name": name, **s})
        print(f"{name:44s} {s['verdict']:6s} {s['shapes'][0]} against {s['shapes'][1]}: not comparable per band")
    return s


print("pairs, mean absolute log difference per band over 6 synthetic clips")
pairs = {name: summarize("pair", name, a, b) for name, (a, b) in PAIRS.items()}
print("one field changed from HiFi-GAN V1")
single = {f: summarize("single", f, HIFIGAN_V1, replace(HIFIGAN_V1, **{f: v})) for f, v in SINGLE.items()}

try:                                       # the pinned HiFi-GAN call shape, on the installed PyTorch
    torch.stft(torch.zeros(4096), 1024, 256, window=torch.hann_window(1024), center=False)
    outcome = "returned"
except RuntimeError as error:
    outcome = "raised: " + str(error).splitlines()[0][:120]
print(f"torch {torch.__version__}: stft without return_complex {outcome}")

path = labkit.write_run(LAB, "contract-diff", rows, {
    "question": "Which contract mismatches move log-mel values, and by how much per band?",
    "workload": {"configuration": "6 synthetic clips of 2 s, 22.05 kHz, 6 speakers, 3 styles"},
    "aggregated_metrics": {"pairs": pairs, "single_field": single, "torch": torch.__version__, "stft_call": outcome},
    "known_limitations": ["synthetic audio", "library conventions reimplemented in NumPy, not the libraries"]})
print(f"wrote {len(rows)} rows to {path}")
