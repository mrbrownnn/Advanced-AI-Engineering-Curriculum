"""Lab E: single against batched inference for three toy recognizers.

    python experiments/run_parity.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from batching import frame_mask, make_batch, max_difference, padding_ratios, real_frames  # noqa: E402
from bugged_batcher import DynamicBatcher  # noqa: E402
from toy_asr import CHECKPOINTS, load_model, make_clip, token_errors, transcript  # noqa: E402

torch.set_num_threads(1)
RATE, CLIPS = 16000, 24
rng = np.random.default_rng(77)
data = [make_clip(rng) for _ in range(CLIPS)]
clips, refs = [w for w, _ in data], [transcript(y) for _, y in data]
symbols = sum(len(r) for r in refs)
rows, summary = [], {}


def run_single(model, do_normalize):
    out = [model(make_batch([c], do_normalize)[0]) for c in clips]
    return [f[0] for f, _ in out], [transcript(z[0].argmax(-1)) for _, z in out]


def errors(texts):
    return sum(token_errors(r, t) for r, t in zip(refs, texts)) / symbols


print(f"{CLIPS} clips of 1 s, zero-padded. Token error rate of single inference is the baseline.")
print("checkpoint     input norm  mask  ratio  max feature diff  changed transcripts  error rate  single")
for name, (_, trained_with) in CHECKPOINTS.items():
    model = load_model(name, LAB / "fixtures")
    single, texts = run_single(model, trained_with)
    base = errors(texts)
    conditions = [("clip", False), ("clip", True)] + ([("padded", True)] if trained_with else [])
    for over, use_mask in conditions:
        for total in (1, 2, 3, 10):
            batch, lengths = make_batch(clips, trained_with, over, pad_to=total * RATE)
            mask = frame_mask(lengths, batch.shape[1]) if use_mask else None
            parts = [model(batch[i:i + 8], None if mask is None else mask[i:i + 8]) for i in range(0, CLIPS, 8)]
            features, logits = (torch.cat(p) for p in zip(*parts))
            got = [transcript(z[:real_frames(n)].argmax(-1)) for z, n in zip(logits, lengths)]
            row = {"checkpoint": name, "input_norm": over if trained_with else "none", "mask": use_mask,
                   "ratio": padding_ratios(lengths, batch.shape[1])[0], "max_diff": max_difference(single, features),
                   "changed": sum(a != b for a, b in zip(got, texts)), "error_rate": errors(got), "single_error_rate": base}
            rows.append(row)
            print(f"{name:14s} {row['input_norm']:10s} {str(use_mask):5s} {row['ratio']:5.2f} {row['max_diff']:15.2e}"
                  f" {row['changed']:17d}/{CLIPS} {row['error_rate']:11.3f} {base:7.3f}")
    # Wrong input normalization for this checkpoint, without any padding.
    wrong = errors(run_single(model, not trained_with)[1])
    summary[name] = {"single_error_rate": base, "error_rate_with_the_other_normalize_flag": wrong,
                     "max_diff": {f"{r['input_norm']}, mask {r['mask']}, ratio {r['ratio']:.2f}": r["max_diff"]
                                  for r in rows if r["checkpoint"] == name}}
    print(f"{name}: do_normalize={trained_with} gives {base:.3f}; do_normalize={not trained_with} gives {wrong:.3f}")

print("\ndynamic batcher, layer-norm checkpoint, clips of 0.6 to 2.5 s\nmax ratio   max feature diff   clips above 1e-4")
model = load_model("toy-layer", LAB / "fixtures")
mixed = [make_clip(rng, s)[0] for s in rng.uniform(0.6, 2.5, 32)]
alone = [model(make_batch([c], True)[0])[0][0] for c in mixed]
for limit in (0.0, 0.1, 0.3, 0.7):
    diff = [max_difference([a], b[None]) for a, b in zip(alone, DynamicBatcher(model, True, limit).run(mixed))]
    rows.append({"part": "batcher", "max_ratio": limit, "max_diff": max(diff), "above": sum(d > 1e-4 for d in diff)})
    print(f"{limit:9.1f} {max(diff):18.2e} {sum(d > 1e-4 for d in diff):13d}/{len(mixed)}")

path = labkit.write_run(LAB, "parity", rows, {
    "question": "How far is batched inference from single inference, by normalization layer, mask and padding ratio?",
    "workload": {"clips": CLIPS, "seconds": 1.0, "padded_seconds": [1, 2, 3, 10]},
    "aggregated_metrics": summary,
    "known_limitations": ["toy tone recognizers trained on synthetic clips of equal length",
                          "one checkpoint per type, so differences between types include training noise"]})
print(f"\nwrote {len(rows)} rows to {path}")
