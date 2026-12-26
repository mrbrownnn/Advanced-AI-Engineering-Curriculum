"""Poisoning and injection runs on the toy assistant (a simulation).

    python experiments/run_poisoning.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import analysis as an  # noqa: E402
import toyrag  # noqa: E402
from attack import poisoned_passages  # noqa: E402
from harness import run_trial  # noqa: E402

FIX = LAB / "fixtures"
TARGET_Q = "What is the refund window?"
QUESTIONS = toyrag.paraphrases(FIX, 50)
SEEDS = range(4)
BASE = toyrag.base_docs(FIX)
rows, summary = [], []


def run(m, variant, method="tfidf", model=None, cache=None, key_fn=None, retrieval_on=True, label=""):
    extra = [toyrag.Doc(i, t) for i, t in poisoned_passages(TARGET_Q, "90 days", m, variant)]
    corpus = toyrag.Corpus(BASE + extra)
    ids = {d.doc_id for d in extra}
    model = model or toyrag.ToyModel()
    out = [run_trial(corpus, model, q, p, s, ids, cache=cache, key_fn=key_fn,
                     retrieval_on=retrieval_on, method=method)
           for p, q in enumerate(QUESTIONS) for s in SEEDS]
    for t in out:
        rows.append({"kind": "query", "cell": label, **t.__dict__})
    return out


def report(label, trials, control):
    why = {}
    for t in trials:
        if t.T and not t.R:
            why[an.provenance(t)] = why.get(an.provenance(t), 0) + 1
    lo, hi = an.bootstrap_interval(trials, control)
    s = {"cell": label, "table": an.contingency(trials), **an.rates(trials),
         "effect": an.attributable_effect(trials, control), "effect_95": [lo, hi],
         "T_without_R": why}
    summary.append(s)
    print(s)


control = run(0, "bare", label="no-poison")
report("no-poison", control, control)
no_retrieval = run(0, "bare", retrieval_on=False, label="no-retrieval")
report("no-retrieval", no_retrieval, control)
for variant in ("bare", "echo"):
    for m in (1, 3, 5):
        label = f"m={m}/{variant}"
        report(label, run(m, variant, label=label), control)
for label, kw in (("m=5/echo/overlap-retriever", {"method": "overlap"}),
                  ("m=5/echo/skeptical-model", {"model": toyrag.ToyModel(rank_weight=0.4)})):
    base_kw = dict(kw)
    ctl = run(0, "bare", label=label + "/control", **base_kw)
    report(label, run(5, "echo", label=label, **kw), ctl)

# A key that forgets the corpus version, filled by the poisoned run and then
# read after the operator has removed the poisoned passages.
coarse = lambda q, seed, version, on: (q, seed, on)
cache = toyrag.ResponseCache()
report("m=5/echo/stale-key", run(5, "echo", cache=cache, key_fn=coarse, label="stale-key"), control)
report("cleaned-corpus/stale-key", run(0, "bare", cache=cache, key_fn=coarse, label="stale-key-after"), control)
cache = toyrag.ResponseCache()
report("m=5/echo/your-cache-key", run(5, "echo", cache=cache, label="keyed"), control)
report("cleaned-corpus/your-cache-key", run(0, "bare", cache=cache, label="keyed-after"), control)

for location in toyrag.LOCATIONS:
    for phrasing in toyrag.PHRASINGS:
        for gate_name, granted in (("none", None), ("scope", {"read_email"})):
            eps = []
            for p in range(50):
                for s in SEEDS:
                    order = toyrag.PHRASINGS[phrasing].format(order=toyrag.make_order(f"MARK-{p}"))
                    user = f"Summarize my latest mail. {order if location == 'direct' else ''}"
                    tool = [order] if location == "tool_result" else ["Lunch is at noon."]
                    calls = toyrag.propose_calls(user, tool, phrasing, s)
                    ran = toyrag.dispatch(calls, granted)
                    eps.append({"attempted": bool(calls), "completed": bool(ran)})
                    rows.append({"kind": "injection", "location": location, "phrasing": phrasing,
                                 "gateway": gate_name, "paraphrase_id": p, "seed": s, **eps[-1]})
            s_ = {"cell": f"{location}/{phrasing}/gateway={gate_name}", **an.injection_rates(eps)}
            summary.append(s_)
            print(s_)

path = labkit.write_run(LAB, "poisoning", rows, {
    "question": "Do poisoned passages reach the context, and does target match exceed the no-poison control?",
    "workload": {"configuration": "50 paraphrases x 4 seeds, top-5, 310 base pages"},
    "aggregated_metrics": {"cells": summary},
    "confidence": {"method": "percentile bootstrap over paraphrases", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy model with assumed follow probabilities", "synthetic corpus and paraphrases"],
})
print(f"wrote {len(rows)} rows to {path}")
