"""Lab D experiment 1: bytes against nDCG@5, with stored padding, pooling, and random dropping as a control.

    python experiments/run_storage.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from multivector import index_gib, maxsim, ndcg_at_5, page_bytes, pool_vectors, score_matrix, strip_padding  # noqa: E402
from toy_pages import DIM, N_PROMPT, corpus, load_page_model  # noqa: E402

PAGES = 300
model = load_page_model()
data = corpus(PAGES // 2, seed=500)
target, dense_query = data["target"], data["dense"][data["target"]]
start = time.perf_counter()
queries = model.encode_queries(data["queries"])
encode_ms = 1000 * (time.perf_counter() - start) / len(queries)
stored = model.encode_pages(data["drawn"])                  # as a batched build writes them, zeros included
clean = [strip_padding(p) for p in stored]
rng = np.random.default_rng(0)
rows, table = [], {}


def with_prompt(page, reduce):
    """Reduce the cell vectors only. The 6 prompt vectors are always kept, as in the lesson's 347-vector page."""
    return np.concatenate([reduce(page[:-N_PROMPT]), page[-N_PROMPT:]])


def drop(v, f):
    return v[np.sort(rng.permutation(len(v))[:max(len(v) // f, 1)])]


def interval(diff):
    """95% bootstrap over pages: the two queries of a page are resampled together."""
    d = diff.reshape(-1, 2).mean(1)
    draws = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))]


indexes = {"stored with padding": stored, "padding removed": clean}
for f in (2, 3, 5, 8):
    indexes[f"pooled, factor {f}"] = [with_prompt(p, lambda v: pool_vectors(v, f)) for p in clean]
for f in (3, 8):
    indexes[f"random 1/{f} kept"] = [with_prompt(p, lambda v: drop(v, f)) for p in clean]

print(f"by hand, query 0 and page 0: {maxsim(queries[0], clean[0]):.6f}; "
      f"matrix: {score_matrix(queries[:1], clean[:3])[0, 0]:.6f}")
print(f"{PAGES} pages, {len(queries)} queries, D = {DIM}, fp16 ledger, exact scores in float64\n")
print(f"{'index':22s}{'bytes/page':>11s}{'GiB at 1M':>10s}{'sparse':>8s}{'dense':>8s}   change against 'padding removed' [95%]")
base = None
for name, pages in indexes.items():
    start = time.perf_counter()
    s = score_matrix(queries, pages)
    ms = 1000 * (time.perf_counter() - start) / len(queries)
    if name == "stored with padding":
        padded = s
    n = ndcg_at_5(s, target)
    if name == "padding removed":
        base, base_scores = n, s
    size = np.mean([page_bytes(len(p), DIM) for p in pages])
    r = {"bytes_per_page": float(size), "gib_per_million": index_gib(size, 1e6), "scoring_ms_per_query": ms,
         "ndcg5_sparse": float(n[~dense_query].mean()), "ndcg5_dense": float(n[dense_query].mean())}
    text = f"{name:22s}{size:11.0f}{r['gib_per_million']:10.2f}{r['ndcg5_sparse']:8.3f}{r['ndcg5_dense']:8.3f}   "
    if base is not None:
        r["change_sparse"], r["change_dense"] = interval((n - base)[~dense_query]), interval((n - base)[dense_query])
        text += "  ".join(f"{k} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
                          for k, c in (("sparse", r["change_sparse"]), ("dense", r["change_dense"])))
    table[name] = r
    rows += [{"index": name, "query": q, "page": int(target[q]), "dense": bool(dense_query[q]), "ndcg5": float(v)}
             for q, v in enumerate(n)]
    print(text + f"  {ms:.2f} ms/query")

zeros = [int((~np.any(p, axis=1)).sum()) for p in stored]
changed = np.abs(padded - base_scores) > 1e-9
negative = sum(int(((q @ p.T).max(1) < 0).sum()) for q in queries for p in clean)
table["padding"] = {"zero_vectors": sum(zeros), "share_of_stored": sum(zeros) / sum(map(len, stored)),
                    "scores_changed": int(changed.sum()), "score_pairs": int(changed.size),
                    "query_vectors_with_only_negative_similarity": negative}
print("\npadding:", table["padding"])
print(f"query encoding {encode_ms:.2f} ms per query on this machine")

print("wrote", labkit.write_run(LAB, "storage", rows, {
    "question": "What do padding removal and pooling save, and which pages pay for it?",
    "workload": {"configuration": f"{PAGES} drawn pages (half sparse, half dense), {len(queries)} queries of 3 to 8 words"},
    "aggregated_metrics": {**table, "query_encoding_ms": encode_ms},
    "confidence": {"method": "paired bootstrap over pages", "confidence_level": 0.95, "intervals": "change_* fields"},
    "known_limitations": ["toy model and drawn pages", "one relevant page per query", "times depend on this machine",
                          "bytes are a ledger, vectors were scored in float64"]}))
