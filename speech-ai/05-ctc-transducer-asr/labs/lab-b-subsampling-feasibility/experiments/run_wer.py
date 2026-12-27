"""Lab B experiment 2: train four tiny CTC models (4x or 8x, characters or BPE) and compare WER.

Synthetic features, 30 invented words, a 64-piece BPE. Takes about 20 s.

    python experiments/run_wer.py
    python experiments/run_wer.py --steps 600        # a larger training budget, one to two minutes
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ctc_model import TinyEncoder, greedy_ids, log_posteriors, train_ctc  # noqa: E402
from frames import is_feasible, paired_wer_difference  # noqa: E402
from metrics import edit_counts, error_rates, wer_interval  # noqa: E402
from toy_speech import BpeTokenizer, CharTokenizer, Voice, lexicon  # noqa: E402

args = argparse.ArgumentParser()
args.add_argument("--steps", type=int, default=150)
args.add_argument("--seed", type=int, default=0)
args = args.parse_args()
STEPS, BATCH, TRAIN, TEST = args.steps, 20, 1000, 120
words, voice = lexicon(30), Voice(0)


def make(n, seed, speed=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        text = [words[j] for j in rng.integers(0, len(words), int(rng.integers(3, 7)))]
        out.append(voice.say(text, float(rng.uniform(8, 20)) * speed, np.random.default_rng([seed, i])))
    return out


train, test, fast = make(TRAIN, 1), make(TEST, 2), make(TEST, 2, speed=1.3)
rows, table, errors = [], {}, {}
for name, tok in {"char": CharTokenizer(), "bpe-64": BpeTokenizer(words, 64)}.items():
    targets = [tok.encode(u.words) for u in train]
    for k in (4, 8):
        torch.manual_seed(args.seed)
        model = TinyEncoder(len(tok.pieces) + 1, k)
        zeroed = float(np.mean([not is_feasible(len(u.feats), y, k) for u, y in zip(train, targets)]))
        losses = train_ctc(model, train, targets, k, STEPS, batch=BATCH)
        for split, data in (("test", test), ("test at 1.3x speed", fast)):
            pairs, ok = [], []
            for u in data:
                hyp = tok.decode(greedy_ids(log_posteriors(model, u)))
                pairs.append((u.words, hyp))
                ok.append(is_feasible(len(u.feats), tok.encode(u.words), k))
                rows.append({"tokenizer": name, "subsampling": k, "split": split, "rate": u.rate, "feasible": ok[-1],
                             "ref": " ".join(u.words), "hyp": " ".join(hyp), "errors": sum(edit_counts(u.words, hyp))})
            key = f"{name} {k}x / {split}"
            errors[key] = [sum(edit_counts(*p)) for p in pairs]
            table[key] = r = {**error_rates(pairs), "ci95": wer_interval(pairs), "infeasible_share": 1 - float(np.mean(ok)),
                              "train_share_with_zeroed_loss": zeroed, "last_loss": float(np.mean(losses[-20:]))}
            for label, want in (("feasible", True), ("infeasible", False)):
                part = [p for p, o in zip(pairs, ok) if o == want]
                r[f"wer_{label}_part"] = error_rates(part)["wer"] if part else None
            print(f"{key:32s} WER {r['wer']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] D {r['del']:.3f}  infeasible "
                  f"{r['infeasible_share']:.2f}  WER feasible/infeasible part {r['wer_feasible_part']} / "
                  f"{r['wer_infeasible_part']}  zeroed in training {zeroed:.2f}")
diff = {}
for split, data in (("test", test), ("test at 1.3x speed", fast)):
    for name in ("char", "bpe-64"):
        d = paired_wer_difference(errors[f"{name} 4x / {split}"], errors[f"{name} 8x / {split}"], [len(u.words) for u in data])
        diff[f"{name} / {split}"] = d
        print(f"WER(8x) - WER(4x), {name}, {split}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
print("wrote", labkit.write_run(LAB, "wer", rows, {
    "question": "Does 8x subsampling cost accuracy, and does the answer depend on the tokenizer?",
    "workload": {"configuration": f"{TRAIN} training and {TEST} test utterances, {STEPS} steps of {BATCH}, model seed {args.seed}"},
    "aggregated_metrics": {"table": table, "wer_8x_minus_4x": diff},
    "confidence": {"method": "bootstrap over test utterances", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["one training seed per cell, so intervals exclude training variance",
                          "synthetic features, 30 words, tiny model"]}))
