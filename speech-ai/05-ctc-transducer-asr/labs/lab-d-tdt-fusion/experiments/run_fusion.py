"""Lab D experiment 2: shallow fusion against ILME on a shifted text domain (RNN-T head, beam search).

Weights are chosen on target-domain dev data. Test data is used once per chosen system.

    python experiments/run_fusion.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from fusion import fused, internal_lm, term_recall  # noqa: E402
from metrics import bootstrap, edit_counts, error_rates, wer_interval  # noqa: E402
from tdt_toy import VOCAB, Domains, TokenLM, Toy, beam_search, dataset  # noqa: E402

LAMBDAS, MUS, BONUSES = (0.0, 0.2, 0.4, 0.6), (0.0, 0.2, 0.4), (0.5, 1.0, 1.5, 2.0, 2.5)
toy, text = Toy(), Domains()
rng = np.random.default_rng(3)
ext = TokenLM([text.target(rng) for _ in range(3000)])
ilm_cache: dict = {}


def ilm(context):
    key = tuple(context[-2:])
    if key not in ilm_cache:
        ilm_cache[key] = internal_lm(toy.logits("rnnt", None, key), VOCAB)
    return ilm_cache[key]


def run(data, lam, mu, bonus=0.0, beam=4):
    """`bonus` is a constant per emitted token: a control that knows nothing about the source domain."""
    def score(lp, context):
        return fused(lp, ext(context), ilm(context), lam, mu) + bonus
    return [(y, beam_search(toy, enc, score, beam)) for y, enc in data]


def summary(pairs):
    return {**error_rates(pairs), "ci95": wer_interval(pairs), "term_recall": term_recall(pairs, text.terms)}


def show(name, r):
    print(f"{name:44s} WER {r['wer']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] S {r['sub']:.3f} I {r['ins']:.3f} D {r['del']:.3f}"
          f"  term recall {r['term_recall']:.3f}")


def encoded(n, seed, domain):
    return [(y, toy.encode(x)) for y, x, _ in dataset(n, seed, domain)]


dev, test, source_test = encoded(40, 300, text.target), encoded(120, 301, text.target), encoded(60, 302, text.source)
grid = {(l, m, 0.0): summary(run(dev, l, m)) for l in LAMBDAS for m in MUS}
grid |= {(l, 0.0, b): summary(run(dev, l, 0.0, b)) for l in LAMBDAS[1:] for b in BONUSES}
for k, r in grid.items():
    show(f"dev lambda {k[0]} mu {k[1]} bonus {k[2]}", r)


def best(allowed):
    return min((k for k in grid if allowed(*k)), key=lambda k: (grid[k]["wer"], -grid[k]["term_recall"], k))


chosen = {"no LM": (0.0, 0.0, 0.0), "shallow fusion": best(lambda l, m, b: m == 0 and b == 0),
          "shallow fusion + token bonus": best(lambda l, m, b: m == 0), "ILME": best(lambda l, m, b: b == 0)}
final, pairs_of, rows = {}, {}, []
for split, data in (("target test", test), ("source test", source_test)):
    for name, w in chosen.items():
        pairs_of[split, name] = p = run(data, *w)
        final[f"{split} / {name}"] = r = {**summary(p), "weights": w}
        rows += [{"split": split, "system": name, "ref": a, "hyp": b} for a, b in p]
        show(f"{split} / {name} {w}", r)
diff = {}
for other in ("shallow fusion", "shallow fusion + token bonus"):
    d = [(sum(edit_counts(r, a)) - sum(edit_counts(r, b)), len(r))
         for (r, a), (_, b) in zip(pairs_of["target test", "ILME"], pairs_of["target test", other])]
    d = np.array(d)
    diff[other] = (float(d[:, 0].sum() / d[:, 1].sum()), *bootstrap(d, lambda a: a[:, 0].sum() / a[:, 1].sum()))
    print(f"target test, WER(ILME) - WER({other}): {diff[other][0]:+.4f} [{diff[other][1]:+.4f}, {diff[other][2]:+.4f}]")
recall_gap = {}
for other in ("shallow fusion", "shallow fusion + token bonus"):
    a, b = pairs_of["target test", "ILME"], pairs_of["target test", other]

    def gap(idx, a=a, b=b):
        return term_recall([a[i] for i in idx], text.terms) - term_recall([b[i] for i in idx], text.terms)
    everyone = np.arange(len(a))
    recall_gap[other] = (gap(everyone), *bootstrap(everyone, gap, n_boot=300))
    print(f"target test, recall(ILME) - recall({other}): " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*recall_gap[other]))
wide = {b: summary(run(test[:60], *chosen["ILME"], beam=b)) for b in (1, 2, 8)}
for b, r in wide.items():
    show(f"target test (first 60) / ILME weights, beam {b}", r)
print("wrote", labkit.write_run(LAB, "fusion", rows, {
    "question": "Does subtracting the internal LM help out of domain, and is it more than a length effect?",
    "workload": {"configuration": "RNN-T head, beam 4; dev 40, target test 120, source test 60 synthetic utterances"},
    "aggregated_metrics": {"dev_grid": {"/".join(map(str, k)): r for k, r in grid.items()}, "final": final,
                           "ilme_minus": diff, "ilme_minus_recall": recall_gap, "beam_width": wide},
    "confidence": {"method": "paired bootstrap over utterances", "confidence_level": 0.95, "intervals": "ci95, ilme_minus"},
    "known_limitations": ["toy model and token bigram LM", "the target domain is built from five fixed terms"]}))
