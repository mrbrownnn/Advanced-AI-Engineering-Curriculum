"""Lab A experiment 2: LM weight and word bonus tuned on dev, reported once on test.

Posteriors are synthetic (see _shared/ctc_toy.py). WER here says nothing about real speech.

    python experiments/run_decoder_grid.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_beam import prefix_beam_search  # noqa: E402
from ctc_toy import SYMBOLS, BigramLM, Text, dataset, decode_words  # noqa: E402
from decode import greedy, pick_weights  # noqa: E402
from metrics import error_rates, wer_interval  # noqa: E402

ALPHAS, BETAS = (0.0, 0.3, 0.6, 1.0), (0.0, 0.5, 1.0, 2.0, 3.0)
BEAM = 8
text = Text(seed=0)
rng = np.random.default_rng(1)
corpus = [text.sentence(rng) for _ in range(2000)]
lm = BigramLM(corpus)
capital_lm = BigramLM([[w.capitalize() for w in s] for s in corpus])      # same text, other normalization
dev, test = dataset(40, 10, text), dataset(80, 11, text)
long_test = dataset(20, 12, text, low=16, high=21)
rows = []


def run(split, data, name, decode):
    start = time.perf_counter()
    pairs = [(ref, decode_words(decode(lp))) for ref, lp in data]
    ms = 1000 * (time.perf_counter() - start) / len(data)
    rows.extend({"split": split, "system": name, "ref": " ".join(r), "hyp": " ".join(h)} for r, h in pairs)
    return {**error_rates(pairs), "ci95": wer_interval(pairs), "ms_per_utt": ms}


def fused(alpha, beta, model=lm, beam=BEAM):
    return lambda lp: prefix_beam_search(lp, beam=beam, lm=model, alpha=alpha, beta=beta, symbols=SYMBOLS)[0][0]


def show(name, r):
    print(f"{name:42s} WER {r['wer']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  S {r['sub']:.3f}  "
          f"I {r['ins']:.3f}  D {r['del']:.3f}  {r['ms_per_utt']:.1f} ms/utt")


grid = {(a, b): run("dev", dev, f"a={a} b={b}", fused(a, b)) for a in ALPHAS for b in BETAS}
for k, r in grid.items():
    show(f"dev alpha {k[0]} beta {k[1]}", r)
alpha, beta = pick_weights(grid)
print(f"chosen on dev: alpha {alpha}, beta {beta}\n")

systems = {"greedy": greedy, "beam, no LM": lambda lp: prefix_beam_search(lp, beam=BEAM)[0][0],
           "beam + LM, dev weights": fused(alpha, beta), "beam + LM, beta 3": fused(alpha, 3.0),
           "beam + capitalized LM": fused(alpha, beta, capital_lm),
           "greedy, blank read as last class": lambda lp: greedy(lp, blank=len(SYMBOLS) - 1)}
final = {}
for split, data in (("test", test), ("long test", long_test)):
    for name, d in systems.items():
        final[f"{split} / {name}"] = r = run(split, data, name, d)
        show(f"{split} / {name}", r)
beams = {b: run("test", test, f"beam {b}", fused(alpha, beta, beam=b)) for b in (1, 2, 4, 16)}
for b, r in beams.items():
    show(f"test / dev weights, beam {b}", r)
print("wrote", labkit.write_run(LAB, "decoder-grid", rows, {
    "question": "Do dev-tuned LM weights lower WER, and what does a large word bonus buy?",
    "workload": {"configuration": f"synthetic posteriors; dev 40, test 80, long test 20 utterances; beam {BEAM}"},
    "aggregated_metrics": {"dev_grid": {f"{a}/{b}": r for (a, b), r in grid.items()}, "chosen": [alpha, beta],
                           "test": final, "beam_width": beams},
    "confidence": {"method": "bootstrap over utterances", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["posteriors are drawn, not predicted by a model", "12-word vocabulary",
                          "decode time is pure Python"]}))
