"""Lab A experiment: prompt, retrieval, and a LoRA SFT adapter on two failure classes.

Needs your lora.py from Lab B. The model is a toy, but the training is real. Prices come
from fixtures/prices.yaml and are assumptions. Change them there, before you run.

    python experiments/run_decision.py
"""
import pathlib
import sys

import numpy as np
import torch
import yaml

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import toylm  # noqa: E402
import toyworld as w  # noqa: E402

labkit.use_impl(LAB, "lab-b-memory-lora-mechanics")
from decision import (adapter_cost, break_even_requests, format_verdict, freshness_verdict, paired_interval,  # noqa: E402
                      prompt_cost, rag_cost, recall_at_k)
from lora import apply_lora  # noqa: E402
from retriever import Doc, Index  # noqa: E402

PRICE = yaml.safe_load((LAB / "fixtures" / "prices.yaml").read_text())
RANK, ALPHA, LR, TRAIN_SEEDS = 8, 16, 3e-3, (0, 1, 2)
rows, summary = [], {}


def answer(model, items, new_tokens=12):
    return w.grade(toylm.generate(model, [p for p, _ in items], new_tokens), items)


def adapter(examples, epochs, seed):
    torch.manual_seed(seed)
    model = toylm.load_base()
    apply_lora(model, toylm.ALL_LINEAR, RANK, ALPHA)
    return model, toylm.fit(model, examples, epochs=epochs, lr=LR, seed=seed)


# --- Freshness: 20 facts get new random codes after the base model was trained ---------
rng = np.random.default_rng(42)
codes = {e: tuple(int(x) for x in c) for e, c in enumerate(w.base_codes())}
changed = sorted(int(e) for e in rng.choice(w.N_ENTITY, 20, replace=False))
current = {e: Doc(e, c, 0) for e, c in codes.items()}
for e in changed:
    current[e] = Doc(e, tuple(int(x) for x in rng.integers(0, w.N_LETTER, 2)), 1)
HELD_OUT = (2, 3)                                     # phrasings that no SFT run sees
asked = [(e, ph) for e in changed for ph in HELD_OUT]
fact_ids = [e for e, _ in asked]
base = toylm.load_base()


def closed_book(model, entities):
    return answer(model, [w.fact_item(e, current[e].code, ph) for e in entities for ph in HELD_OUT])


def rag(k, replace):
    index = Index(w.N_ENTITY)
    for e, c in codes.items():
        index.write(Doc(e, c, 0))
    for e in changed:
        index.write(current[e], replace=replace)
    noise = np.random.default_rng(7)
    found = [index.search(e, k, noise) for e, _ in asked]
    items = [w.fact_item(e, current[e].code, ph, [t for d in docs for t in w.doc(d.entity, d.code)])
             for (e, ph), docs in zip(asked, found)]
    return answer(base, items), recall_at_k(found, fact_ids, current)


print(f"freshness: base model without help {closed_book(base, changed).mean():.3f} on {len(changed)} changed facts")
retrieval = {}
for k in (1, 3):
    for replace in (True, False):
        ok, recall = rag(k, replace)
        retrieval[k, replace] = ok
        mode = "replace" if replace else "append "
        rows.append({"part": "rag", "k": k, "write": mode.strip(), "accuracy": float(ok.mean()), "recall": recall,
                     "context_tokens": 4 * k})
        print(f"  RAG k={k} {mode}  recall@k {recall:.3f}  accuracy {ok.mean():.3f}  context tokens {4 * k}")
main = retrieval[1, True]
unchanged = [e for e in range(w.N_ENTITY) if e not in changed]
index_cost, retrain_cost = PRICE["index_update"], PRICE["train_and_eval"]
for phrasings in ((0,), (0, 1)):
    for seed in TRAIN_SEEDS:
        examples = [w.fact_item(e, current[e].code, ph) for e in changed for ph in phrasings]
        model, tokens = adapter(examples, 40 // len(phrasings), seed)
        ok = closed_book(model, changed)
        interval = paired_interval(main, ok, fact_ids)
        verdict = freshness_verdict(interval, PRICE["delta"], index_cost, retrain_cost)
        rows.append({"part": "sft_facts", "train_phrasings": len(phrasings), "seed": seed, "accuracy": float(ok.mean()),
                     "unchanged_facts": float(closed_book(model, unchanged).mean()), "train_tokens": tokens,
                     "rag_minus_sft": interval, "verdict": verdict})
        print(f"  SFT on {len(phrasings)} phrasing(s) seed {seed}: accuracy {ok.mean():.3f}, unchanged facts "
              f"{rows[-1]['unchanged_facts']:.3f} | RAG k=1 - SFT {interval[0]:+.3f} [{interval[1]:+.3f}, {interval[2]:+.3f}] -> {verdict}")

# --- Format: records without the instruction block -------------------------------------
fields = list(dict.fromkeys(w.ticket_fields(rng) for _ in range(500)))
long_fields = [w.ticket_fields(rng, note=13) for _ in range(300)]
short, mined = fields[300:450], fields[:300]          # the mined failures are all short tickets
SLICES = {"short": short, "with note": long_fields[:150]}
instruction = len(w.INSTRUCTION) * PRICE["real_tokens_per_toy_token"]
n = PRICE["requests_per_month"]
costs = {"prompt": prompt_cost(n, instruction, PRICE["input_token"]),
         "adapter": adapter_cost(n, PRICE["serve_adapter_per_request"], PRICE["refreshes_per_month"], retrain_cost),
         "rag_k1": rag_cost(n, 4 * PRICE["real_tokens_per_toy_token"], PRICE["input_token"],
                            PRICE["retrieval_per_request"], PRICE["refreshes_per_month"], index_cost)}
even = break_even_requests(instruction, PRICE["input_token"], PRICE["serve_adapter_per_request"],
                           PRICE["refreshes_per_month"], retrain_cost)
print(f"format: assumed monthly cost {costs}, break-even at {even:,.0f} requests per month")
prompted = {s: answer(base, [(w.ticket_prompt(f, w.INSTRUCTION), w.record(f)) for f in fs]) for s, fs in SLICES.items()}
plain = {s: answer(base, [(w.ticket_prompt(f), w.record(f)) for f in fs]).mean().item() for s, fs in SLICES.items()}
print(f"  base without the instruction: {plain}")
DATA = {"short only": mined, "half with note": mined[:150] + long_fields[150:]}
for data, train in DATA.items():
    for seed in TRAIN_SEEDS:
        model, tokens = adapter([(w.ticket_prompt(f), w.record(f)) for f in train], 4, seed)
        for s, fs in SLICES.items():
            ok = answer(model, [(w.ticket_prompt(f), w.record(f)) for f in fs])
            interval = paired_interval(ok, prompted[s], range(len(fs)))
            verdict = format_verdict(interval, PRICE["delta"], costs["adapter"], costs["prompt"])
            rows.append({"part": "format", "train_data": data, "slice": s, "seed": seed, "sft_validity": float(ok.mean()),
                         "prompt_validity": float(prompted[s].mean()), "train_tokens": tokens,
                         "sft_minus_prompt": interval, "verdict": verdict})
            print(f"  SFT on {data:14s} seed {seed} slice {s:9s}: SFT {ok.mean():.3f}, prompt {prompted[s].mean():.3f}  "
                  f"diff {interval[0]:+.3f} [{interval[1]:+.3f}, {interval[2]:+.3f}] -> {verdict}")
path = labkit.write_run(LAB, "decision", rows, {
    "question": "Per failure class, which intervention meets the quality margin at the lowest assumed cost?",
    "workload": {"configuration": f"20 changed facts x 2 held-out phrasings; 150 tickets per slice; LoRA r={RANK}, alpha={ALPHA}"},
    "aggregated_metrics": {"assumed_costs": costs, "assumed_prices": PRICE, "break_even_requests": even},
    "confidence": {"method": "paired percentile bootstrap over facts or tickets", "confidence_level": 0.95, "intervals": "in raw rows"},
    "known_limitations": ["toy model, synthetic facts", "retriever noise and all prices are assumptions",
                          "greedy decoding; each interval is for one training run"]})
print(f"wrote {len(rows)} rows to {path}")
