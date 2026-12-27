"""Lab B experiment 1: one set of outputs, five rules, two systems. SIMULATED counts.

    python experiments/run_rules.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from aggregate import filtered_mean, group_mean, pooled, top_group_share, utterance_mean  # noqa: E402
from bootstrap import difference_interval, wer_interval, weights  # noqa: E402
from population import Population, sample  # noqa: E402

# Three datasets of different size and difficulty. B is better per word but sometimes hallucinates.
SETS = {"read": (0.04, 60), "calls": (0.15, 15), "field": (0.25, 6)}
parts = [sample(Population(base=b, ratio=0.8, p_hallucinate=0.015), n, 6, seed=(1, i))
         for i, (b, n) in enumerate(SETS.values())]
dataset = np.concatenate([[name] * len(p.words) for name, p in zip(SETS, parts)])
speaker = np.concatenate([p.speaker + 1000 * i for i, p in enumerate(parts)])
words, ea, eb = (np.concatenate([getattr(p, f) for p in parts]) for f in ("words", "errors_a", "errors_b"))
# The BREAK: one more speaker, whose microphone was broken, for both systems.
bad_words = np.full(20, 15)
with_bad = {"speaker": np.append(speaker, [9999] * 20), "dataset": np.append(dataset, ["read"] * 20),
            "words": np.append(words, bad_words), "a": np.append(ea, bad_words), "b": np.append(eb, bad_words)}
cases = {"base": {"speaker": speaker, "dataset": dataset, "words": words, "a": ea, "b": eb},
         "plus one bad speaker": with_bad}

rows, summary = [], {}
for case, d in cases.items():
    out = {}
    for sys_ in "ab":
        e, n = d[sys_], d["words"]
        mean, dropped = filtered_mean(e, n)
        out[sys_] = {"pooled": pooled(e, n), "utterance mean": utterance_mean(e, n), "filtered mean": mean,
                     "speaker mean": group_mean(e, n, d["speaker"]), "dataset average": group_mean(e, n, d["dataset"]),
                     "dropped by filter": dropped}
        who, share = top_group_share(e, d["speaker"])
        out[sys_]["top speaker share of errors"] = share
        rows += [{"case": case, "system": sys_, "speaker": int(s), "dataset": str(k), "words": int(w), "errors": int(x)}
                 for s, k, w, x in zip(d["speaker"], d["dataset"], n, e)]
    wu, ws = weights(np.arange(len(d["words"]))), weights(d["speaker"])
    out["intervals"] = {"A, utterance bootstrap": wer_interval(d["a"], d["words"], wu),
                        "A, speaker bootstrap": wer_interval(d["a"], d["words"], ws),
                        "B - A, paired, speaker": difference_interval(d["a"], d["b"], d["words"], ws, ws),
                        "B - A, unpaired, speaker": difference_interval(d["a"], d["b"], d["words"], ws,
                                                                        weights(d["speaker"], seed=1))}
    summary[case] = out
    print(f"\n{case}: {len(d['words'])} utterances, {len(np.unique(d['speaker']))} speakers")
    for rule in out["a"]:
        a, b = out["a"][rule], out["b"][rule]
        better = "" if rule[:3] in ("dro", "top") else f"better: {'A' if a < b else 'B' if b < a else '-'}"
        print(f"  {rule:28s} A {a:7.4f}   B {b:7.4f}   {better}")
    for name, (p, lo, hi) in out["intervals"].items():
        print(f"  {name:26s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}]  width {hi - lo:.4f}")
path = labkit.write_run(LAB, "rules", rows, {
    "question": "How far do five aggregation rules disagree on the same outputs?",
    "workload": {"configuration": f"simulated counts; datasets (base rate, speakers) {SETS}; B hallucinates on 1.5%"},
    "aggregated_metrics": summary,
    "confidence": {"method": "percentile bootstrap, 1000 replicates, seeds 0 and 1", "confidence_level": 0.95,
                   "intervals": "inside aggregated_metrics"},
    "known_limitations": ["simulated error counts, not ASR output"]})
print(f"wrote {len(rows)} rows to {path}")
