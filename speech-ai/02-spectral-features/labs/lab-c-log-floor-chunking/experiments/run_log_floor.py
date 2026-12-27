"""Lab C: gain, transients, chunking, log base and PCEN, on features and on a toy recognizer.

Uses your Lab A (framing.py) and Lab B (banks.py). The word error rates belong to the toy
recognizer in _shared/toy_asr.py and to no real model.

    python experiments/run_log_floor.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-frame-conformance", "lab-b-filter-banks")
from banks import filter_bank  # noqa: E402
from bugged_stream import StreamingFeatures  # noqa: E402
from framing import power_spectrogram, window  # noqa: E402
from logfloor import (chunks, clamped_fraction, log_energy, pcen, scale, scale_per_chunk, smoothing)  # noqa: E402
from signals import SR, add_click, utterance  # noqa: E402
from toy_asr import load, paired_wer, transcribe, word_errors  # noqa: E402

CLIPS, CHUNK = 20, 50                              # 50 frames = 0.5 s
WINDOW, BANK = window(400, "hann_periodic"), filter_bank(80, 400)
net, rows, summary = load(80), [], {}


def mel(x):
    return BANK @ power_spectrogram(x, WINDOW, 160)[:, :-1]


def stream(e, final):
    s = StreamingFeatures()
    parts = [s.push(e[:, c]) for c in chunks(e.shape[1], CHUNK)]
    return s.finish() if final else np.concatenate(parts, axis=1)


# 1. Gain on whole clips: where is the shift exactly 0.5, and where is it not?
x = utterance(0, noise_amp=0.02)[0]
base = scale(log_energy(mel(x)))
for name, clip in (("with noise", x), ("noise-free", utterance(0, noise_amp=0.0)[0])):
    y0 = scale(log_energy(mel(clip)))
    for db in (-40, -20, 20):
        shift = scale(log_energy(mel(clip * 10 ** (db / 20)))) - y0
        off = float((np.abs(shift - db / 40) > 1e-6).mean())
        summary[f"gain {db:+d} dB, {name}"] = {"expected_shift": db / 40, "share_not_shifted_exactly": off,
                                               "min_shift": float(shift.min()), "max_shift": float(shift.max())}
        print(f"gain {db:+d} dB, {name:10s}: expected shift {db / 40:+.2f}, observed {shift.min():+.4f} to "
              f"{shift.max():+.4f}, {100 * off:.1f}% of values differ")

# 2. Twenty clips per scene, with and without a click near the start.
SCENES = {"noisy room": (0.1, 0.02), "quiet room": (0.1, 1e-5), "quiet room, low level": (0.01, 1e-6)}
CONDITIONS = {
    "whole file": lambda e: scale(log_energy(e)),
    "natural log": lambda e: scale(log_energy(e, "ln")),
    "peak per chunk": lambda e: scale_per_chunk(log_energy(e), CHUNK),
    "stream, provisional": lambda e: stream(e, False),
    "stream, final": lambda e: stream(e, True),
}
for scene, (amp, noise_amp), click in [(k, v, c) for k, v in SCENES.items() for c in (False, True)]:
    errors, words = {}, []
    for seed in range(CLIPS):
        x, spans = utterance(seed, amp=amp, noise_amp=noise_amp)
        ref = [w for w, _, _ in spans]
        words.append(len(ref))
        e = mel(add_click(x, 100, seed=seed) if click else x)
        log_e, whole = log_energy(e), scale(log_energy(e))
        per_chunk = [clamped_fraction(log_e[:, c]) for c in chunks(e.shape[1], CHUNK)]
        shared = [clamped_fraction(log_e[:, c], log_e.max()) for c in chunks(e.shape[1], CHUNK)]
        for name, make in CONDITIONS.items():
            y = make(e)
            hyp = transcribe(net, y)
            errors.setdefault(name, []).append(word_errors(ref, hyp))
            rows.append({"scene": scene, "click": click, "clip": seed, "condition": name,
                         "errors": errors[name][-1], "words": len(ref),
                         "max_diff_vs_whole": float(np.abs(y - whole).max()),
                         "share_changed_vs_whole": float((np.abs(y - whole) > 1e-9).mean()),
                         "clamped_first_chunk": per_chunk[0], "clamped_later_own_peak": float(np.mean(per_chunk[1:])),
                         "clamped_later_file_peak": float(np.mean(shared[1:]))})
    print(f"\n{scene}, {'click at sample 100' if click else 'no click'}")
    sub = [r for r in rows if r["scene"] == scene and r["click"] == click and r["condition"] == "whole file"]
    clamp = {k: float(np.mean([r[k] for r in sub])) for k in
             ("clamped_first_chunk", "clamped_later_own_peak", "clamped_later_file_peak")}
    summary[f"{scene}, clamped, click={click}"] = clamp
    print("  clamped share: first chunk {:.3f}; later chunks {:.3f} with their own peak, {:.3f} with the file peak"
          .format(*clamp.values()))
    for name in CONDITIONS:
        sub = [r for r in rows if r["scene"] == scene and r["click"] == click and r["condition"] == name]
        res = paired_wer(errors["whole file"], errors[name], words)
        res |= {"share_changed": float(np.mean([r["share_changed_vs_whole"] for r in sub])),
                "max_diff": max(r["max_diff_vs_whole"] for r in sub)}
        summary[f"{scene}, {name}, click={click}"] = res
        print(f"  {name:20s} changed {100 * res['share_changed']:5.1f}% (max {res['max_diff']:.3f})   toy WER "
              f"{100 * res['wer_b']:5.1f}%   minus whole file {100 * res['difference']:+5.1f} "
              f"[{100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}]")

# 3. PCEN against log under gain, and with the audio scale its constants were chosen for.
s = smoothing(0.4, SR, 160)
e = mel(utterance(0, noise_amp=0.02)[0])
print("\nmean change after +20 dB, as a share of the feature's own standard deviation")
for name, f in (("log", lambda v: scale(log_energy(v))), ("PCEN, float audio", lambda v: pcen(v, s)),
                ("PCEN, int32-scaled audio", lambda v: pcen(v * 2.0 ** 62, s))):
    y, loud = f(e), f(100 * e)
    summary[f"gain sensitivity, {name}"] = {"relative_change": float(np.abs(loud - y).mean() / y.std()),
                                            "std": float(y.std()), "median": float(np.median(y))}
    print(f"  {name:26s} change {np.abs(loud - y).mean() / y.std():.3f}   std {y.std():.3f}   median {np.median(y):.3f}")
path = labkit.write_run(LAB, "log-floor", rows, {
    "question": "What do gain, a loud transient and chunking do to log-mel features and to a toy recognizer?",
    "workload": {"configuration": f"{CLIPS} synthetic clips, 80 Slaney bins, {CHUNK}-frame chunks"},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired bootstrap over clips", "confidence_level": 0.95,
                   "intervals": "in aggregated_metrics"},
    "known_limitations": ["toy recognizer trained on synthetic words with whole-file peaks", "one chunk length"]})
print(f"wrote {len(rows)} rows to {path}")
