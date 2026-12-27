"""Lab D: parity, one-field toggles, a migration, batching, and extractor time.

Uses your Labs A-C. "Checkpoints" are the toy recognizers in _shared/fixtures. Their word
error rates say nothing about any real model.

    python experiments/run_parity.py
"""
import pathlib
import sys
import time
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-frame-conformance", "lab-b-filter-banks", "lab-c-log-floor-chunking")
import torch_frontend  # noqa: E402
from framing import edge_frames, split_diff  # noqa: E402
from parity import STAGES, Contract, extract_batch, first_divergent, run_stages, stage_diffs  # noqa: E402
from signals import SR, utterance  # noqa: E402
from toy_asr import load, paired_wer, transcribe, word_errors  # noqa: E402

TOL, CLIPS = 1e-5, 30
rows, summary = [], {}


def show(d):
    return "  ".join(f"{s} {'shape' if d[s] == float('inf') else format(d[s], '.0e')}" for s in STAGES)


def finite(d):
    return {k: ("shape" if v == float("inf") else v) for k, v in d.items()}


# 1. Two implementations of one contract: yours (numpy, float64) and torch (float32).
CLIPSET = {"0.4 s": utterance(1, 2)[0][:6400], "7.3 s": utterance(2, 40)[0][:116_800],
           "7.3 s, quiet room": utterance(3, 40, noise_amp=1e-6)[0][:116_800],
           "7.3 s, digital silence between words": utterance(3, 40, noise_amp=0.0)[0][:116_800]}
print("numpy float64 against torch float32")
for n_mels in (80, 128):
    c = Contract(n_mels=n_mels)
    for name, x in CLIPSET.items():
        mine = run_stages(x, c)
        other = torch_frontend.stages(x, mine["filters"])
        d = stage_diffs(other, mine)
        clamped = mine["log"] < mine["log"].max() - 8
        free = float(np.abs(other["output"] - mine["output"])[~clamped].max())
        rows.append({"part": "parity", "n_mels": n_mels, "clip": name, "output_unclamped": free,
                     "clamped_share": float(clamped.mean()), "first": first_divergent(d, TOL), **finite(d)})
        summary[f"parity, {n_mels} bins, {name}"] = free
        print(f"  {n_mels:3d} bins, {name:37s} {show(d)}  unclamped output {free:.1e}  clamped {clamped.mean():.2f}")

# 2. Migration: start from the torchaudio MelSpectrogram defaults in the Lesson 2.6 table, plus a
# hand-written log step, and repair the first divergent stage each time.
print("\nmigration to 128 bins, one repair at a time")
target = Contract(n_mels=128)
current = replace(target, hop=200, trim_last=False, mel_scale="htk", norm=None)
x = CLIPSET["7.3 s"]
for repair in ({}, {"hop": 160}, {"trim_last": True}, {"mel_scale": "slaney"}, {"norm": "slaney"}):
    current = replace(current, **repair)
    d = stage_diffs(run_stages(x, current), run_stages(x, target))
    frames = run_stages(x, current)["power"].shape[1]
    rows.append({"part": "migration", "repair": str(repair), "frames": frames, "first": first_divergent(d, TOL),
                 **finite(d)})
    print(f"  after {str(repair):26s} frames {frames}  first divergent stage: {first_divergent(d, TOL)}")

# 3. One field at a time: where it first shows, how large it is, and what the toy recognizer does.
TOGGLES = {"zero padding": {"pad_mode": "zeros"}, "symmetric window": {"window": "hann_symmetric"},
           "Povey window": {"window": "povey"}, "last frame kept": {"trim_last": False},
           "HTK scale": {"mel_scale": "htk"}, "no filter norm": {"norm": None},
           "HTK, no norm": {"mel_scale": "htk", "norm": None}, "natural log": {"log_base": "ln"},
           "no relative floor": {"relative_floor": False}, "hop 200": {"hop": 200}}
clips = [utterance(s, noise_amp=0.02) for s in range(CLIPS)]
refs = [[w for w, _, _ in spans] for _, spans in clips]
words = [len(r) for r in refs]
for n_mels in (80, 128):
    net, c = load(n_mels), Contract(n_mels=n_mels)
    base = [run_stages(x, c) for x, _ in clips]
    base_err = [word_errors(r, transcribe(net, s["output"])) for r, s in zip(refs, base)]
    print(f"\n{n_mels}-bin toy checkpoint, reference frontend: toy WER {100 * sum(base_err) / sum(words):.1f}%")
    for name, change in TOGGLES.items():
        err, firsts, edge, interior, same = [], set(), 0.0, 0.0, True
        for (x, _), r, b in zip(clips, refs, base):
            s = run_stages(x, replace(c, **change))
            firsts.add(first_divergent(stage_diffs(s, b), TOL) or "none")
            err.append(word_errors(r, transcribe(net, s["output"])))
            same = same and s["output"].shape == b["output"].shape
            if same:
                d = split_diff(s["output"], b["output"], [t for t in edge_frames(len(x), 400, 160)
                                                          if t < b["output"].shape[1]])
                edge, interior = max(edge, d["edge"]), max(interior, d["interior"])
        res = paired_wer(base_err, err, words)
        summary[f"{n_mels} bins, {name}"] = {
            "first": sorted(firsts), "edge": edge if same else None, "interior": interior if same else None, **res}
        rows += [{"part": "toggle", "n_mels": n_mels, "toggle": name, "clip": i, "errors": e, "reference_errors": b,
                  "words": w} for i, (e, b, w) in enumerate(zip(err, base_err, words))]
        size = f"edge {edge:.3f} interior {interior:.3f}" if same else "frame counts differ       "
        print(f"  {name:18s} first {'/'.join(sorted(firsts)):12s} {size}  toy WER "
              f"{100 * res['wer_b']:5.1f}%  change {100 * res['difference']:+5.1f} "
              f"[{100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}]")

# 4. Wrong bin count, and one loud neighbour in a batch.
try:
    transcribe(load(128), run_stages(x, Contract(n_mels=80))["output"])
    loud = "no error"
except RuntimeError as err:
    loud = str(err).splitlines()[0]
print(f"\n80-bin features into the 128-bin toy checkpoint: {loud}")
quiet, neighbour = utterance(0, amp=0.01, noise_amp=1e-4)[0], 100 * utterance(1)[0]
net, own = load(80), extract_batch([quiet, neighbour], Contract(), "sample")[0]
shared = extract_batch([quiet, neighbour], Contract(), "batch")[0]
ref = refs[0]
summary["batch"] = {"max_difference": float(np.abs(own - shared).max()), "words": len(ref),
                    "errors_own_peak": word_errors(ref, transcribe(net, own)),
                    "errors_batch_peak": word_errors(ref, transcribe(net, shared))}
summary["wrong_bin_count"] = loud
print(f"quiet clip next to a loud one: {summary['batch']}")

# 5. Extractor time. A wall-clock measurement on this machine; it varies between runs.
x, c = CLIPSET["7.3 s"], Contract()
bank = run_stages(x, c)["filters"]
for name, fn in (("numpy float64", lambda: run_stages(x, c)), ("torch float32", lambda: torch_frontend.stages(x, bank))):
    times = []
    for _ in range(12):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    ms = 1000 * float(np.median(times[2:])) / (len(x) / SR)
    summary[f"ms per audio second, {name}"] = ms
    print(f"{name}: {ms:.2f} ms per second of audio (median of 10; numpy includes building the filters)")
path = labkit.write_run(LAB, "parity", rows, {
    "question": "Which field makes two frontends diverge, at which stage, and does a recognizer notice?",
    "workload": {"configuration": f"synthetic clips; {CLIPS} clips per toggle; tolerance {TOL}"},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired bootstrap over clips", "confidence_level": 0.95,
                   "intervals": "in aggregated_metrics"},
    "known_limitations": ["toy recognizers, not Whisper", "torch stands in for the second library",
                          "torchaudio, Hugging Face and Kaldi were not run"]})
print(f"wrote {len(rows)} rows to {path}")
