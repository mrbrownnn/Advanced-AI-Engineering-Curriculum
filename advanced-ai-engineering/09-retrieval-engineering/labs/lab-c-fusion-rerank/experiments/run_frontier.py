"""Lab C experiment: branch opportunity, fusion, rerank depth, truncation, and load.

    python experiments/run_frontier.py
Quality is measured on the toy corpus. Time is SIMULATED from the assumed costs below.
"""
import functools
import pathlib
import statistics
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-lexical-vs-dense")
from bm25 import BM25Index, analyze_k, analyze_s  # noqa: E402
from dense import exact_search  # noqa: E402
from fusion import normalize_identity, rrf, union_recall  # noqa: E402
from ir_metrics import ndcg_at_k  # noqa: E402
from queuesim import poisson_arrivals, simulate  # noqa: E402
from rerank import maxsim, pareto, pooled_cosine, rerank, rerank_cost  # noqa: E402
from toycorpus import SLICES, make_world, passages  # noqa: E402
from toyencoder import glossary_encoder  # noqa: E402

K, POOL = 10, 100
MS_BRANCH = {"bm25": 1.0, "bm25-S": 1.0, "dense": 3.0}   # assumed ms per branch search
MS_BATCH, MS_PER_1K_TOKENS = 1.0, 6.0                    # assumed ms per batch / 1000 padded tokens
SERVERS, SLO_MS, RATE = 4, 60.0, 120.0
rows, agg = [], {}

w = make_world(seed=0)
text = {d.id: d.text for d in w.docs}
ids, texts, parent = passages(w.docs)
enc = glossary_encoder(32)
X = enc.encode(texts)
index = {"bm25": BM25Index(analyzer=analyze_k), "bm25-S": BM25Index(analyzer=analyze_s)}
for ix in index.values():
    for i, t in zip(ids, texts):
        ix.add(i, t)


@functools.lru_cache(maxsize=None)
def branch(name, query):
    """Top passages of one branch (passage ids, best first)."""
    if name == "dense":
        return [i for i, _ in exact_search(enc.encode([query])[0], X, ids, 2 * POOL)]
    return [i for i, _ in index[name].search(query, 2 * POOL)]


def articles(name, query, depth=POOL):
    return normalize_identity(branch(name, query), parent)[:depth]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3)


def record(part, label, per_query, **extra):
    """per_query: list of (query, ranking). Adds raw rows, returns mean nDCG by slice and overall."""
    v = {q.id: ndcg_at_k(r, q.grades, K) for q, r in per_query}
    rows.extend({"part": part, "label": label, "query": q.id, "slice": q.slice, "ndcg": v[q.id]} for q, _ in per_query)
    out = {"label": label, "all": mean(v.values()), **{s: mean(v[q.id] for q in w.queries if q.slice == s) for s in SLICES}, **extra}
    agg.setdefault(part, []).append(out)
    print("  ", out)
    return out


print(f"1. Fusion at depth 50, nDCG@{K}. union = share of relevant articles in either branch")
PAIRS = {"complementary (bm25 + dense)": ("bm25", "dense"), "redundant (bm25-K + bm25-S)": ("bm25", "bm25-S")}
for b in ("bm25", "bm25-S", "dense"):
    record("fusion", b, [(q, articles(b, q.text, 50)) for q in w.queries],
           union=mean(union_recall([articles(b, q.text, 50)], q.grades, 50) for q in w.queries))
for name, pair in PAIRS.items():
    lists = {q.id: [articles(b, q.text, 50) for b in pair] for q in w.queries}
    u = mean(union_recall(lists[q.id], q.grades, 50) for q in w.queries)
    miss = sum(union_recall(lists[q.id], q.grades, 50) == 0 for q in w.queries)
    for c in (1, 60):
        record("fusion", f"RRF c={c} {name}", [(q, [d for d, _ in rrf(lists[q.id], c=c)]) for q in w.queries],
               union=u, queries_with_nothing_in_union=miss)
for wl in (0.25, 4.0):
    record("fusion", f"RRF c=60 bm25 weight {wl}, dense weight 1",
           [(q, [d for d, _ in rrf([articles("bm25", q.text, 50), articles("dense", q.text, 50)], [wl, 1])]) for q in w.queries])
raw = [(q, normalize_identity([p for p, _ in rrf([branch("bm25", q.text)[:50], branch("dense", q.text)[:50]])], parent))
       for q in w.queries]
split = mean(len(r) - len(set(parent[p] for p in r)) for q in w.queries for r in [branch("bm25", q.text)[:50]])
record("fusion", "RRF c=60 on raw passage ids (identity after fusion)", raw, duplicate_passages_in_bm25_top50=split)

print("\n2. Rerank depth on the fused list (bm25 + dense, c=60). ms is simulated service time")
fused = {q.id: [d for d, _ in rrf([articles("bm25", q.text), articles("dense", q.text)])] for q in w.queries}
length = {d: len(t.split()) for d, t in text.items()}


@functools.lru_cache(maxsize=None)
def doc_vectors(d, max_len):
    return enc.encode_tokens(" ".join(text[d].split()[:max_len]))


def run(model, depth, max_len, batch):
    fn = {"maxsim": maxsim, "pooled": pooled_cosine}[model]
    per_q, ms, tok, trunc, peak = [], [], [], 0, 0
    for q in w.queries:
        Q = enc.encode_tokens(q.text)
        cand = fused[q.id]
        per_q.append((q, rerank(cand, lambda d: fn(Q, doc_vectors(d, max_len)), depth)))
        c = rerank_cost([length[d] for d in cand[:depth]], batch, max_len)
        ms.append(max(MS_BRANCH["bm25"], MS_BRANCH["dense"]) + MS_BATCH * c["batches"] + MS_PER_1K_TOKENS * c["padded_tokens"] / 1000)
        tok.append(c["padded_tokens"])
        trunc += c["truncated"]
        peak = max(peak, c["peak_batch_tokens"])
    sim = simulate(poisson_arrivals(RATE, 2000, seed=3), [ms[i % len(ms)] for i in range(2000)], servers=SERVERS)
    lat = [r["latency_ms"] for r in sim]
    part = "depth" if (max_len, batch, model) == (999, 16, "maxsim") else "variants"
    return record(part, f"{model} depth={depth} max_len={max_len} batch={batch}", per_q,
                  pool_recall=mean(union_recall([fused[q.id]], q.grades, depth or K) for q in w.queries),
                  service_ms=round(statistics.fmean(ms), 2), padded_tokens=round(statistics.fmean(tok)),
                  truncated=trunc, peak_batch_tokens=peak, loaded_p95_ms=round(float(np.quantile(lat, 0.95)), 1),
                  within_slo=round(sum(x <= SLO_MS for x in lat) / len(lat), 3))


depth_points = [run("maxsim", d, 999, 16) for d in (0, 10, 25, 50, 100)]
print("\n   truncation, model, batch size at depth 50")
for args in (("maxsim", 50, 16, 16), ("maxsim", 50, 32, 16), ("pooled", 50, 999, 16), ("maxsim", 50, 999, 1), ("maxsim", 50, 999, 50)):
    run(*args)

front = {"unloaded": [p["label"] for p in pareto(depth_points + agg["variants"], "service_ms", "all")],
         f"loaded ({RATE:.0f}/s, {SERVERS} servers)": [p["label"] for p in pareto(depth_points + agg["variants"], "loaded_p95_ms", "all")]}
agg["frontier"] = front
print("\n3. Frontier (cheapest first):", *[f"\n   {k}: {v}" for k, v in front.items()])

path = labkit.write_run(LAB, "frontier", rows, {
    "question": "When do fusion and reranking earn their extra work?",
    "workload": {"configuration": "toycorpus seed 0, 600 articles in 24-token passages, 200 queries", "k": K,
                 "offered_per_s": RATE, "servers": SERVERS, "slo_ms": SLO_MS},
    "aggregated_metrics": agg,
    "known_limitations": ["service times come from assumed constants", "MaxSim over static word vectors, no contextual encoder",
                          "one corpus seed; slices of 40 queries"]})
print(f"wrote {len(rows)} rows to {path}")
