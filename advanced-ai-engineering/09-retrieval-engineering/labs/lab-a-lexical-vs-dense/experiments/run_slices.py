"""Lab A experiment: BM25 and exact dense search on five query slices.

    python experiments/run_slices.py
Writes per-query rows (raw.jsonl) and slice means (result.yaml) under results/.
"""
import pathlib
import statistics
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bm25 import BM25Index, analyze_k, analyze_s  # noqa: E402
from dense import exact_search  # noqa: E402
from ir_metrics import ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from toycorpus import BOILERPLATE, SLICES, make_world  # noqa: E402
from toyencoder import ToyEncoder, glossary_encoder  # noqa: E402

K = 10
SEEDS = (0, 1, 2)
rows = []


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def bm25_system(docs, **kw):
    ix = BM25Index(**kw)
    for d in docs:
        ix.add(d.id, d.text)
    return lambda q: ix.search(q, K)


def dense_system(docs, enc, metric="cosine"):
    X, ids = enc.encode([d.text for d in docs]), [d.id for d in docs]
    return lambda q: exact_search(enc.encode([q])[0], X, ids, K, metric)


for seed in SEEDS:
    w = make_world(seed=seed)
    systems = {
        "bm25-K": bm25_system(w.docs, analyzer=analyze_k),
        "bm25-S": bm25_system(w.docs, analyzer=analyze_s),
        "bm25-S-index/K-query": bm25_system(w.docs, analyzer=analyze_s, query_analyzer=analyze_k),
        "bm25-K-rsj": bm25_system(w.docs, analyzer=analyze_k, idf_kind="rsj"),
        # local: fitted on these 600 articles. glossary: fitted elsewhere (see toyencoder.py).
        **{f"local-{n}": dense_system(w.docs, ToyEncoder.fit([d.text for d in w.docs], n)) for n in (32, 128)},
        **{f"glossary-{n}": dense_system(w.docs, glossary_encoder(n)) for n in (16, 32, 64)},
        "glossary-32-ip": dense_system(w.docs, glossary_encoder(32), "ip"),
    }
    for q in w.queries:
        for name, search in systems.items():
            t0 = time.perf_counter()
            ranking = [d for d, _ in search(q.text)]
            us = (time.perf_counter() - t0) * 1e6
            rows.append({"seed": seed, "query": q.id, "slice": q.slice, "system": name, "ranking": ranking,
                         "recall": recall_at_k(ranking, q.grades, K), "rr": reciprocal_rank(ranking, q.grades, K),
                         "ndcg": ndcg_at_k(ranking, q.grades, K), "empty": not ranking, "wall_us": us})

table = {}
names = list(dict.fromkeys(r["system"] for r in rows))
print(f"nDCG@{K} by slice ({len(SEEDS)} corpora x 40 queries per slice)")
print(f"{'system':22s}" + "".join(f"{s:>14s}" for s in SLICES) + f"{'empty':>8s}{'median us':>11s}")
for n in names:
    mine = [r for r in rows if r["system"] == n]
    table[n] = {s: {m: mean([r[m] for r in mine if r["slice"] == s]) for m in ("ndcg", "recall", "rr")} for s in SLICES}
    table[n]["empty_queries"] = sum(r["empty"] for r in mine)
    print(f"{n:22s}" + "".join(f"{table[n][s]['ndcg']:14.3f}" for s in SLICES)
          + f"{table[n]['empty_queries']:8d}{statistics.median(r['wall_us'] for r in mine):11.0f}")

# Complementarity: does either branch find what the other misses?
pairs = {}
by = {(r["seed"], r["query"], r["system"]): r for r in rows}
grades = {(s, q.id): q.grades for s in SEEDS for q in make_world(seed=s).queries}
for dense, s in [(d, s) for d in ("local-32", "glossary-32") for s in SLICES]:
    if s == SLICES[0]:
        print(f"\n{dense} minus bm25-K at depth {K}")
    agg = []
    for (seed, qid, name), a in by.items():
        if name != "bm25-K" or a["slice"] != s:
            continue
        b = by[seed, qid, dense]
        rel = set(grades[seed, qid])
        A, B = set(a["ranking"]) & rel, set(b["ranking"]) & rel
        agg.append({"diff": b["ndcg"] - a["ndcg"], "union": len(A | B) / len(rel),
                    "only_a": len(A - B) / len(rel), "only_b": len(B - A) / len(rel),
                    "overlap": len(set(a["ranking"]) & set(b["ranking"])) / K})
    pairs[f"{dense}/{s}"] = {"ndcg_diff": mean([x["diff"] for x in agg]),
                "dense_wins": sum(x["diff"] > 1e-9 for x in agg), "bm25_wins": sum(x["diff"] < -1e-9 for x in agg),
                "ties": sum(abs(x["diff"]) <= 1e-9 for x in agg),
                "relevant_only_bm25": mean([x["only_a"] for x in agg]),
                "relevant_only_dense": mean([x["only_b"] for x in agg]),
                "union_recall": mean([x["union"] for x in agg]), "topk_overlap": mean([x["overlap"] for x in agg])}
    print(f"  {s:13s}", pairs[f"{dense}/{s}"])

# Corpus statistics change: 400 long templated notes join the index. No old article changes.
w = make_world(seed=0)
ix = BM25Index(analyzer=analyze_k)
for d in w.docs:
    ix.add(d.id, d.text)
before = {q.id: ix.search(q.text, K) for q in w.queries}
avg0 = ix.avgdl
for i in range(400):
    ix.add(f"z{i:03d}", " ".join(BOILERPLATE * 3 + ["router", "reboot"]))
moved = {q.id for q in w.queries
         if [d for d, _ in ix.search(q.text, K + 400) if d[0] != "z"][:K] != [d for d, _ in before[q.id]]}
drift = {"avgdl_before": round(avg0, 2), "avgdl_after": round(ix.avgdl, 2),
         "queries_with_reordered_old_articles": len(moved), "queries": len(w.queries)}
print("\ncorpus refresh:", drift)

path = labkit.write_run(LAB, "slices", rows, {
    "question": "Do BM25 and exact dense search have complementary strengths by query slice?",
    "workload": {"configuration": "toycorpus.make_world, 600 articles, 200 queries, seeds 0-2", "k": K},
    "aggregated_metrics": {"by_slice": table, "pairs": pairs, "corpus_refresh": drift},
    "known_limitations": ["synthetic corpus", "co-occurrence encoder, not a trained neural encoder",
                          "the glossary encoder is assumed to have seen synonyms used interchangeably",
                          "wall_us is this Python code on this machine, not a search engine"]})
print(f"wrote {len(rows)} rows to {path}")
