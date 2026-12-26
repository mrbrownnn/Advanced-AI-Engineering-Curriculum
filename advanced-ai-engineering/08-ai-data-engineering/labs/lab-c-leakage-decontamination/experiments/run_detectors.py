"""Lab C, part 1: detectors x thresholds against planted relations.

    python experiments/run_detectors.py [worlds]
"""
import pathlib
import random
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import detectors as D  # noqa: E402
from splits import cluster  # noqa: E402
from world import DERIVED, LEGIT, make_world, recall_accuracy  # noqa: E402

WORLDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
CONFIGS = [("exact", 1.0), ("normalized", 1.0)] + [(d, t) for d, ts in {
    "3-gram": (0.8, 0.5, 0.3, 0.15), "minhash64": (0.5, 0.3), "concept": (0.9, 0.75, 0.6, 0.45)}.items() for t in ts]
AUDIT = 200


def similarity(name, a_docs, b_docs, lexicon):
    """Score matrix. Set-based scores are computed with one shared index for speed."""
    prep = {"exact": lambda t: t, "normalized": D.normalize, "3-gram": D.shingles,
            "minhash64": lambda t: D.minhash_signature(D.shingles(t), 64),
            "concept": lambda t: D.concepts_of(t, lexicon)}[name]
    fn = {"3-gram": D.jaccard, "minhash64": D.minhash_similarity, "concept": D.concept_similarity}.get(name, D.exact_match)
    A, B = [prep(d.text) for d in a_docs], [prep(d.text) for d in b_docs]
    return np.array([[fn(a, b) for b in B] for a in A])


rows = []
for w in range(WORLDS):
    world = make_world(w)
    items, corpus = world["items"], world["corpus"]
    kinds = np.array([d.kind for d in corpus])
    derived = np.isin(kinds, DERIVED)
    before, oracle = recall_accuracy(items, corpus), recall_accuracy(items, [d for d in corpus if d.kind not in DERIVED])
    minority = [d for d in corpus if d.kind == "minority"]
    cache = {}
    for name, thr in CONFIGS:
        if name not in cache:
            cache[name] = (similarity(name, items, corpus, world["lexicon"]),
                           similarity(name, minority, minority, world["lexicon"]))
        s, self_s = cache[name]
        flag = s.max(0) >= thr
        a = D.audit(flag.tolist(), derived.tolist())
        left = np.flatnonzero(~flag)
        sample = random.Random(100 + w).sample(left.tolist(), AUDIT)
        found = int(derived[sample].sum())
        ids = [d.id for d in minority]
        pairs = [(ids[i], ids[j]) for i, j in zip(*np.where(np.triu(self_s >= thr, 1)))]
        kept = len(set(cluster(ids, pairs).values()))
        rows.append({"world": w, "detector": name, "threshold": thr, **a,
                     **{f"flag_{k}": float(flag[kinds == k].mean()) for k in DERIVED + LEGIT},
                     "score_before": before, "score_after": recall_accuracy(items, [corpus[i] for i in left]),
                     "score_oracle": oracle, "residual_true": float(derived[left].mean()), "audit_found": found,
                     "residual_upper95": D.residual_upper_bound(found, AUDIT),
                     "minority_lost_in_dedup": 1 - kept / len(ids)})

summary = {}
short = ("verb", "case", "near", "para", "tran", "topic", "templ", "unrel", "minor")
print(f"mean over {WORLDS} worlds. Share of documents flagged, by planted kind; then benchmark score after removal")
print(f"{'detector':15s} " + " ".join(f"{h:>5s}" for h in short) + "   prec  rec |  score | resid  <=95% | minority lost")
for name, thr in CONFIGS:
    sub = [r for r in rows if (r["detector"], r["threshold"]) == (name, thr)]
    m = {k: float(np.mean([r[k] for r in sub if r[k] is not None])) for k in sub[0] if k not in ("world", "detector", "threshold")}
    summary[f"{name}@{thr}"] = {k: round(v, 4) for k, v in m.items()}
    print(f"{name + '@' + str(thr):15s} " + " ".join(f"{m['flag_' + k]:5.2f}" for k in DERIVED + LEGIT)
          + f"  {m['precision']:5.2f} {m['recall']:4.2f} | {m['score_after']:6.3f} | {m['residual_true']:.3f}  {m['residual_upper95']:.3f} | {m['minority_lost_in_dedup']:.2f}")
print(f"benchmark score with nothing removed: {m['score_before']:.3f}; with exactly the derived documents removed: {m['score_oracle']:.3f}")

path = labkit.write_run(LAB, "detectors", rows, {
    "question": "Which planted derivatives does each detector miss, and which legitimate documents does it remove?",
    "workload": {"configuration": f"{WORLDS} worlds, 120 benchmark items, {len(corpus)} corpus documents, audit of {AUDIT} unflagged"},
    "aggregated_metrics": summary,
    "known_limitations": ["invented words; one derivative type per leaked item", "the concept matcher uses a lexicon with 15% gaps, not a learned embedding",
                          "the toy model recalls perfectly; real contamination effects can be smaller"],
})
print(f"wrote {path}")
