"""Lab D experiment 2: what a raw score means. Query length, direction, and two versions of query processing.

    python experiments/run_scores.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from multivector import length_normalized, ndcg_at_5, score_matrix, strip_padding  # noqa: E402
from toy_pages import corpus, load_page_model, make_query  # noqa: E402

model = load_page_model()
data = corpus(100, seed=600)
pages = [strip_padding(p) for p in model.encode_pages(data["drawn"])]
dense = np.flatnonzero(data["dense"])                       # only dense pages have 20 different words
relevant = np.zeros((len(dense), len(pages)), bool)
relevant[np.arange(len(dense)), dense] = True
rng = np.random.default_rng(1)
texts = {n: [make_query(rng, data["grids"][p], n) for p in dense] for n in (3, 8, 20)}
rows, table = [], {}


def quality(s, cut):
    said = s >= cut
    return {"precision": float((said & relevant).sum() / max(said.sum(), 1)), "recall": float((said & relevant).sum() / relevant.sum())}


def f1(s, cut):
    q = quality(s, cut)
    return 2 * q["precision"] * q["recall"] / max(q["precision"] + q["recall"], 1e-12)


def scores(n, n_aug):
    q = model.encode_queries(texts[n], n_aug)
    raw = score_matrix(q, pages)
    return raw, length_normalized(raw, q)


def span(x):
    return [round(float(v), 3) for v in np.percentile(x, [5, 50, 95])]


print("scores by query length, 10 augmentation tokens; 5% / 50% / 95%")
all_scores = {(n, a): scores(n, a) for n in texts for a in (0, 5, 10)}
for n in texts:
    raw, norm = all_scores[n, 10]
    table[f"length {n}"] = r = {"bound": n + 10, "raw_relevant": span(raw[relevant]), "raw_other": span(raw[~relevant]),
                                "normalized_relevant": span(norm[relevant]), "normalized_other": span(norm[~relevant])}
    print(f"  {n:2d} words:", r)

cuts = {}
for i, kind in enumerate(("raw", "normalized")):
    s = all_scores[8, 10][i]
    cuts[kind] = max(np.unique(s[relevant]), key=lambda c: f1(s, c))
print("\none cut-off per score type, chosen for the best F1 on the 8-word queries", {k: round(float(v), 3) for k, v in cuts.items()})
for i, kind in enumerate(cuts):
    for n, a in ((3, 10), (8, 10), (20, 10), (8, 5)):
        r = quality(all_scores[n, a][i], cuts[kind])
        table[f"cut-off {kind}, {n} words, {a} augmentation tokens"] = r
        rows.append({"score": kind, "words": n, "augmentation": a, **r})
        print(f"  {kind:10s} {n:2d} words, {a:2d} aug: precision {r['precision']:.3f}  recall {r['recall']:.3f}")

print("\nranking with another number of augmentation tokens at query time (the page index is unchanged)")
for n in texts:
    r = {a: float(ndcg_at_5(all_scores[n, a][0], dense).mean()) for a in (0, 5, 10)}
    top = float((all_scores[n, 5][0].argmax(1) == all_scores[n, 10][0].argmax(1)).mean())
    shift = float(np.median(all_scores[n, 10][0] - all_scores[n, 5][0]))
    table[f"versions, {n} words"] = {"ndcg5_by_augmentation": r, "same_top_page_5_vs_10": top, "median_raw_shift": shift}
    print(f"  {n:2d} words: nDCG@5", {k: round(v, 3) for k, v in r.items()}, f"same top page 5 vs 10: {top:.2f}, raw score shift {shift:+.2f}")

print("\ndirection, 100 dense pages and their 100 queries, 8 words")
q = model.encode_queries(texts[8])
own = [pages[p] for p in dense]
eye = np.arange(len(dense))
systems = {"text -> page, MaxSim over page vectors": score_matrix(q, own),
           "page -> text, page used as the query": score_matrix(own, q),
           "page -> text, the forward score transposed": score_matrix(q, own).T}
for name, s in systems.items():
    table[name] = r = {"top1": float((s.argmax(1) == eye).mean()), "ndcg5": float(ndcg_at_5(s, eye).mean())}
    rows.append({"direction": name, **r})
    print(f"  {name:45s} top-1 {r['top1']:.3f}  nDCG@5 {r['ndcg5']:.3f}")

print("wrote", labkit.write_run(LAB, "scores", rows, {
    "question": "Can one raw MaxSim cut-off serve all query lengths, directions and library versions?",
    "workload": {"configuration": "200 drawn pages; 100 queries each of 3, 8 and 20 words from the dense pages"},
    "aggregated_metrics": {**table, "cut_offs": {k: float(v) for k, v in cuts.items()}},
    "known_limitations": ["toy model and drawn pages", "cut-off chosen and tested on the same 8-word queries",
                          "20-word queries are longer than any in training"]}))
