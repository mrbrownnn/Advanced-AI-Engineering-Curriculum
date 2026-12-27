"""Lab C: two toy heads, two contracts, matched and mismatched mels, three kinds of material.

    python experiments/run_families.py          # add --wav to save clips for a blind listening test
"""
import argparse
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-mel-contract-diff")
from contract import HIFIGAN_V1, VOCOS  # noqa: E402
from melspec import log_mel  # noqa: E402
from metrics import log_f0_rmse, mel_l1, paired_interval, voicing_error  # noqa: E402
from proxies import spectral_distance, track_f0  # noqa: E402
from render import HEADS  # noqa: E402
from toyvoc import frame_centres, frame_targets, train_on_audio  # noqa: E402
from voices import speakers, utterance  # noqa: E402

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--wav", action="store_true")
args = args.parse_args()

# Vocos-style fields at 22.05 kHz, so that both contracts describe the same audio.
CONTRACTS = {"HiFi-GAN fields": HIFIGAN_V1, "Vocos-style fields": replace(VOCOS, sample_rate=22050)}


def conditions(c):
    """The mel actually fed to a vocoder trained on contract c: one field wrong at a time."""
    return {"matched": c, "floor": replace(c, log_floor=1e-7 if c.log_floor == 1e-5 else 1e-5),
            "f_max": replace(c, f_max=None if c.f_max else 8000.0),
            "scale": replace(c, scale="htk" if c.scale == "slaney" else "slaney"),
            "norm": replace(c, norm=None if c.norm else "slaney"), "power": replace(c, power=2.0)}


STYLES, METRICS = ("read", "expressive", "singing"), ("mel_l1", "spectral", "log_f0_rmse", "voicing_error")
people = speakers(18)
train = [utterance(p, 100 * i + j, style, 1.6)[:2] for i, p in enumerate(people[:12])
         for j, style in enumerate(("read", "expressive", "read"))]                # singing is never trained on
test = [(p.name, style, *utterance(p, 9000 + 10 * i + j, style, 0.6)[:2]) for i, p in enumerate(people[12:])
        for j, style in enumerate(STYLES)]
rows, wavs = [], {}
for cname, c in CONTRACTS.items():
    backbone = train_on_audio(c, train)
    for speaker, style, audio, f0 in test:
        for cond, fed in conditions(c).items():
            prediction = backbone.predict(log_mel(audio, fed))
            true_f0 = frame_targets(audio, f0, c)[1]
            outputs = {head: render(prediction, c) for head, render in HEADS.items()}
            if cond == "matched":
                outputs["original (tracker error only)"] = audio
            for head, y in outputs.items():
                f0_out = track_f0(y, frame_centres(len(true_f0), c)[:-1], c.sample_rate)
                rows.append({"contract": cname, "head": head, "condition": cond, "speaker": speaker, "style": style,
                             "mel_l1": mel_l1(audio, y, c), "spectral": spectral_distance(audio, y),
                             "log_f0_rmse": log_f0_rmse(true_f0[:-1], f0_out),
                             "voicing_error": voicing_error(true_f0[:-1], f0_out)})
                wavs[f"{cname}-{head}-{cond}-{speaker}-{style}"] = y


def column(metric, **where):
    chosen = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return np.array([r[metric] for r in chosen]), np.array([r["speaker"] for r in chosen])


def ok_f0(cname, head, cond):
    """Clips that still have a frame voiced in both tracks. log_f0_rmse says nothing about the others."""
    return np.isfinite(column("log_f0_rmse", contract=cname, head=head, condition=cond)[0]).sum()


means, paired = {}, {}
for cname in CONTRACTS:
    for head in (*HEADS, "original (tracker error only)"):
        for style in STYLES:
            m = {k: np.nanmean(column(k, contract=cname, head=head, condition="matched", style=style)[0]) for k in METRICS}
            means[f"{cname} / {head} / {style}"] = m
            print(f"matched {cname:18s} {head:30s} {style:10s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
for cname in CONTRACTS:
    for head in HEADS:
        for cond in ("floor", "f_max", "scale", "norm", "power"):
            cell = {}
            for k in METRICS:
                a, g = column(k, contract=cname, head=head, condition="matched")
                b, _ = column(k, contract=cname, head=head, condition=cond)
                ok = np.isfinite(a) & np.isfinite(b)
                cell[k] = paired_interval(a[ok], b[ok], g[ok]) if ok.any() else (np.nan,) * 3
            cell["clips_with_f0"] = int(ok_f0(cname, head, cond))
            paired[f"{cname} / {head} / {cond}"] = cell
            print(f"mismatch - matched {cname:18s} {head:12s} {cond:6s} "
                  + "  ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in cell.items() if k in METRICS)
                  + f"  clips with f0 {cell['clips_with_f0']}/{len(test)}")
probe = {}
for cname in CONTRACTS:
    for style in STYLES:
        a, g = column("log_f0_rmse", contract=cname, head="time-domain", condition="matched", style=style)
        b, _ = column("log_f0_rmse", contract=cname, head="Fourier", condition="matched", style=style)
        ok = np.isfinite(a) & np.isfinite(b)
        probe[f"{cname} / {style}"] = paired_interval(a[ok], b[ok], g[ok])
        print(f"log-f0 RMSE, Fourier - time-domain, {cname:18s} {style:10s} "
              "{:+.3f} [{:+.3f}, {:+.3f}]".format(*probe[f"{cname} / {style}"]))
path = labkit.write_run(LAB, "families", rows, {
    "question": "Do matched contracts beat mismatched ones, and does the Fourier head lose pitch on singing?",
    "workload": {"configuration": "6 held-out synthetic speakers x 3 styles x 0.6 s; backbones trained on read and expressive"},
    "aggregated_metrics": {"matched": means, "mismatch_minus_matched": paired, "fourier_minus_time_domain_f0": probe},
    "confidence": {"method": "paired bootstrap over speakers", "confidence_level": 0.95, "intervals": "in place"},
    "known_limitations": ["toy regression vocoders, no adversarial training", "synthetic audio", "no listening test"]})
if args.wav:
    from scipy.io import wavfile
    for name, y in wavs.items():
        file = path / "wav" / (name.replace(" ", "_") + ".wav")
        file.parent.mkdir(exist_ok=True)
        wavfile.write(file, 22050, (np.clip(y, -1, 1) * 32767).astype(np.int16))
print(f"wrote {len(rows)} rows to {path}")
