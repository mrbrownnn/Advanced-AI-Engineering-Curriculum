"""Lab D optional part: number-format mismatch on a tiny random transformer.

Sampling runs token by token in one format, the trainer pass over whole sequences in another.
The weights and texts are synthetic. The rounding is real, but its size belongs to this toy.

    python experiments/run_mismatch.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from correction import ess, first_minibatch_clip, mismatch, mismatch_by_bin, sequence_is, token_is  # noqa: E402
from toy_lm import ToyLM, rollout, score  # noqa: E402

BATCH, LENGTH, SEEDS = 64, 64, 3
EDGES = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
TYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
PAIRS = [("bf16", "fp32"), ("bf16", "bf16"), ("fp16", "fp32"), ("fp32", "fp32")]      # sampler, trainer

rows, summary, sampled = [], {}, {}
for sampler, trainer in PAIRS:
    runs = []
    for seed in range(SEEDS):
        if (sampler, seed) not in sampled:
            sampled[sampler, seed] = rollout(ToyLM(seed, TYPES[sampler]), BATCH, LENGTH, seed)
        tokens, roll = sampled[sampler, seed]
        old = score(ToyLM(seed, TYPES[trainer]), tokens)
        for length in (LENGTH // 2, LENGTH):
            o, r, mask = old[:, :length], roll[:, :length], np.ones((BATCH, length))
            seq, tok = sequence_is(o, r, mask), token_is(o, r, mask)
            row = {"sampler": sampler, "trainer": trainer, "seed": seed, "length": length, **mismatch(o, r, mask),
                   "token_weight_max": float(tok.max()), "token_weight_q99": float(np.quantile(tok, 0.99)),
                   "token_ess": ess(tok) / tok.size,
                   "sequence_log_weight_sd": float(np.log(seq).std()), "sequence_weight_max": float(seq.max()),
                   "sequence_ess": ess(seq) / BATCH,
                   "clip_decoupled": first_minibatch_clip(o, r, mask, 0.2, False),
                   "clip_bypass_eps_0.2": first_minibatch_clip(o, r, mask, 0.2, True),
                   "clip_bypass_eps_0.02": first_minibatch_clip(o, r, mask, 0.02, True),
                   "bins": mismatch_by_bin(o, r, mask, EDGES)}
            for cap in (1.05, 1.5, 2.0, 5.0):
                cut = sequence_is(o, r, mask, cap)
                row[f"sequence_ess_cap_{cap}"], row[f"truncated_cap_{cap}"] = ess(cut) / BATCH, float((seq > cap).mean())
            rows.append(row)
            if length == LENGTH:
                runs.append(row)
    name = f"sampler {sampler}, trainer {trainer}"
    s = summary[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]
                         if k not in ("sampler", "trainer", "seed", "length", "bins")}
    s["bins"] = [{"low": lo, "high": hi, "n": sum(r["bins"][i]["n"] for r in runs),
                  **{k: float(np.average([r["bins"][i][k] or 0 for r in runs], weights=[max(r["bins"][i]["n"], 1e-9) for r in runs]))
                     for k in ("k3", "mean_abs")}} for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:]))]
    short = float(np.mean([r["sequence_log_weight_sd"] for r in rows if (r["sampler"], r["trainer"]) == (sampler, trainer)
                           and r["length"] == LENGTH // 2]))
    s["sequence_log_weight_sd_half_length"] = short
    print(f"{name}: k1 {s['k1']:.2e}  k3 {s['k3']:.2e}  mean |log ratio| {s['mean_abs']:.2e}  largest token weight {s['token_weight_max']:.3f}")
    print(f"   sequence log-weight s.d. {short:.4f} at {LENGTH // 2} tokens, {s['sequence_log_weight_sd']:.4f} at {LENGTH}; "
          f"ESS/B {s['sequence_ess']:.4f}, " + ", ".join(f"C={c}: {s[f'sequence_ess_cap_{c}']:.4f} ({s[f'truncated_cap_{c}']:.0%} cut)"
                                                       for c in (1.05, 1.5, 2.0, 5.0)))
    print(f"   first-minibatch clip: decoupled {s['clip_decoupled']:.4f}, bypass {s['clip_bypass_eps_0.2']:.5f} at eps 0.2, "
          f"{s['clip_bypass_eps_0.02']:.4f} at eps 0.02")
    print("   by trainer probability: " + "; ".join(f"[{b['low']}, {b['high']}) n={b['n']} |lr| {b['mean_abs']:.2e} k3 {b['k3']:.1e}" for b in s["bins"]))
path = labkit.write_run(LAB, "mismatch", rows, {
    "question": "Where does the log-probability mismatch sit, and what does truncation do to the effective sample size?",
    "workload": {"configuration": f"random transformer, 64 tokens, {BATCH} responses x {LENGTH} tokens, {SEEDS} seeds"},
    "aggregated_metrics": summary,
    "known_limitations": ["untrained toy model on a CPU, not an inference engine", "both sides share one implementation, so only "
                          "number format and batching differ", "zero staleness: the weights are identical"]})
print(f"wrote {len(rows)} rows to {path}")
