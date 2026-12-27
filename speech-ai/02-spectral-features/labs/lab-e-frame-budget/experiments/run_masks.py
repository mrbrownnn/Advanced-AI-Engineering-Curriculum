"""Lab E experiment 2: what a copied SpecAugment policy masks, and what the fill value does.

Uses your Labs A-C for features and the toy recognizer in _shared. The recognizer was
trained without masks, so its error rate measures how strong a perturbation is. It does
not measure the benefit of training with masks.

    python experiments/run_masks.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-frame-conformance", "lab-b-filter-banks", "lab-c-log-floor-chunking")
from banks import filter_bank  # noqa: E402
from budget import LB, SM, apply_masks, draw_masks, frames, masked_fraction, rederive  # noqa: E402
from framing import power_spectrogram, window  # noqa: E402
from logfloor import log_energy, scale  # noqa: E402
from signals import utterance  # noqa: E402
from toy_asr import load, paired_wer, transcribe, word_errors  # noqa: E402

DRAWS, SECONDS, CLIPS = 4000, 10, 40
rows, summary = [], {}

print(f"{SECONDS} s utterance, {DRAWS} draws per cell; the policies were written for hop 160 and 80 bins")
for policy_name, policy in (("LB", LB), ("SM", SM)):
    for hop, n_mels in ((160, 80), (80, 80), (320, 80), (160, 128), (320, 128)):
        for kind, used in (("copied", policy), ("re-derived", rederive(policy, 160, 80, hop, n_mels))):
            n = frames(SECONDS, hop)
            rng = np.random.default_rng((hop, n_mels))
            draws = [draw_masks(used, n_mels, n, rng) for _ in range(DRAWS)]
            row = {"part": "coverage", "policy": policy_name, "hop": hop, "n_mels": n_mels, "kind": kind,
                   "F": used.F, "T": used.T,
                   "longest_mask_s": max(w for d in draws for a, _, w in d if a == "time") * hop / 16_000,
                   "mean_masked_s": float(np.mean([masked_fraction(d, "time", n) for d in draws])) * SECONDS,
                   "mean_masked_channels": float(np.mean([masked_fraction(d, "mel", n_mels) for d in draws]))}
            rows.append(row)
            summary[f"{policy_name}, hop {hop}, {n_mels} bins, {kind}"] = row
            print(f"  {policy_name} hop {hop} {n_mels:3d} bins {kind:10s} F={used.F:2d} T={used.T:3d}  longest "
                  f"{row['longest_mask_s']:.2f} s  mean {row['mean_masked_s']:.3f} s  "
                  f"channels {100 * row['mean_masked_channels']:.1f}%")

print("\nfill value under the Whisper scaling, LB masks, toy recognizer")
net, bank, win = load(80), filter_bank(80, 400), window(400, "hann_periodic")
for scene, (amp, noise_amp) in {"noisy room": (0.1, 0.02), "quiet room": (0.1, 1e-5), "loud": (3.0, 0.6)}.items():
    errors, shift, means, words = {}, {}, [], []
    for seed in range(CLIPS):
        x, spans = utterance(seed, amp=amp, noise_amp=noise_amp)
        ref, y = [w for w, _, _ in spans], scale(log_energy(bank @ power_spectrogram(x, win, 160)[:, :-1]))
        words.append(len(ref))
        means.append(float(y.mean()))
        masks = draw_masks(LB, *y.shape, np.random.default_rng(seed))
        for name, feats in (("no mask", y), ("mean", apply_masks(y, masks)), ("zero", apply_masks(y, masks, 0.0))):
            hit = word_errors(ref, transcribe(net, feats))
            errors.setdefault(name, []).append(hit)
            shift.setdefault(name, []).append(float(abs(feats.mean() - y.mean())))
            rows.append({"part": "fill", "scene": scene, "clip": seed, "fill": name, "errors": hit, "words": len(ref)})
    res = paired_wer(errors["mean"], errors["zero"], words)
    summary[f"fill, {scene}"] = {"feature_mean": float(np.mean(means)), "wer_no_mask": sum(errors["no mask"]) / sum(words),
                                 "wer_mean_fill": res["wer_a"], "wer_zero_fill": res["wer_b"],
                                 "zero_minus_mean": res["difference"], "ci95": res["ci95"],
                                 "mean_shift_zero": float(np.mean(shift["zero"])),
                                 "mean_shift_mean": float(np.mean(shift["mean"]))}
    s = summary[f"fill, {scene}"]
    print(f"  {scene:11s} feature mean {s['feature_mean']:+.2f}  toy WER: no mask {100 * s['wer_no_mask']:.1f}%, mean "
          f"{100 * res['wer_a']:.1f}%, zero {100 * res['wer_b']:.1f}%, zero minus mean {100 * res['difference']:+.1f} "
          f"[{100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}]")
path = labkit.write_run(LAB, "masks", rows, {
    "question": "What does a copied policy mask after a frontend change, and is a zero fill neutral?",
    "workload": {"configuration": f"{DRAWS} mask draws per cell; {CLIPS} synthetic clips per scene"},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired bootstrap over clips", "confidence_level": 0.95,
                   "intervals": "in aggregated_metrics"},
    "known_limitations": ["no model is trained with masks", "toy recognizer and synthetic words", "no time warping"]})
print(f"wrote {len(rows)} rows to {path}")
