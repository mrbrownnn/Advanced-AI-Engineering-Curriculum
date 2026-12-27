"""Lab B experiment 2: decoding paths compared on matched sentences and seeds. Simulation.

    python experiments/run_paths.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from decode import edit_counts, excess_ngrams, generate  # noqa: E402
from sampling import Sampler  # noqa: E402
from toy_tts import EOS, FRAMES_PER_WORD, Session, make_sentence, recognise  # noqa: E402

KINDS, COPIES, SENTENCES = ("normal", "long", "repetitive", "numbers"), (0.0, 0.15, 0.3, 0.45), 24
PATHS = {
    "port RAS": Sampler("code"),
    "paper RAS": Sampler("paper"),
    "nucleus, no RAS": Sampler("none"),
    "engine top-k, no RAS": Sampler("none", top_p=1.1),     # top_p above 1 leaves top_k = 25 alone
    "port RAS tau 0.15": Sampler("code", tau=0.15),
    "paper RAS tau 0.15": Sampler("paper", tau=0.15),
    "port RAS, EOS unmasked": Sampler("code", mask_eos=False),
}
METRICS = ("excess_bigrams", "insertions", "deletions", "wer", "max_len_hit", "short_stop", "duration_ratio", "trigger_rate")

rows = []
for copy in COPIES:
    for kind in KINDS:
        for seed in range(SENTENCES):
            x = make_sentence(kind, seed)
            for path_name, sampler in PATHS.items():
                out = generate(Session(x, copy), EOS, x.text_tokens, sampler, seed)
                heard, text = recognise(out.codes), list(x.words)
                sub, ins, dele = edit_counts(text, heard)
                rows.append({"copy": copy, "kind": kind, "seed": seed, "path": path_name,
                             "excess_bigrams": excess_ngrams(heard, text), "insertions": ins, "deletions": dele,
                             "wer": (sub + ins + dele) / len(text), "max_len_hit": int(out.stop == "max_len"),
                             "short_stop": int(out.stop == "eos" and len(out.codes) <= out.min_len),
                             "duration_ratio": len(out.codes) / (FRAMES_PER_WORD * len(text)),
                             "trigger_rate": float(np.mean(out.fired))})

rng = np.random.default_rng(0)
summary = {}
for copy in COPIES:
    for kind in KINDS:
        print(f"copy {copy}, {kind}")
        cell = {p: [r for r in rows if (r["copy"], r["kind"], r["path"]) == (copy, kind, p)] for p in PATHS}
        for name, part in cell.items():
            s = {m: float(np.mean([r[m] for r in part])) for m in METRICS}
            for m in ("excess_bigrams", "max_len_hit", "wer"):      # paired by sentence against the reference path
                d = np.array([a[m] - b[m] for a, b in zip(part, cell["port RAS"])])
                means = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
                s[f"{m}_minus_port_ci95"] = [float(v) for v in np.quantile(means, [0.025, 0.975])]
            summary[f"copy {copy} / {kind} / {name}"] = s
            lo, hi = s["max_len_hit_minus_port_ci95"]
            print(f"  {name:23s} excess 2-grams {s['excess_bigrams']:5.2f}  ins {s['insertions']:5.2f}  "
                  f"del {s['deletions']:5.2f}  WER {s['wer']:5.2f}  max_len {s['max_len_hit']:4.0%} "
                  f"(vs port {lo:+.2f}..{hi:+.2f})  duration x{s['duration_ratio']:.2f}  trigger {s['trigger_rate']:4.0%}")
path = labkit.write_run(LAB, "paths", rows, {
    "question": "Which decoding path repeats, skips or runs away, and which metric shows it?",
    "workload": {"configuration": f"toy codec LM, {SENTENCES} sentences per cell, copy strengths {COPIES}"},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired bootstrap over sentences", "confidence_level": 0.95, "intervals": "inside summary"},
    "known_limitations": ["the tendency to repeat is the assumed parameter `copy`", "toy recogniser, one speaker, no audio"]})
print(f"wrote {len(rows)} rows to {path}")
