"""Builds labs/lab-d-loaded-release/fixtures/releases.json from the Lab A, B and C references.

    python make_fixture.py            (run from this directory; seeded, rewrites the file)
Four releases of one toy search system answer 150 queries in two settings:
  offline: exact dense search, no tenant filter, every article indexed;
  served:  the release's own filtered graph search under the tenant filter. "stale" is the
           same on a replica that has not yet indexed the newest 60 articles.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LABS = HERE.parents[2] / "09-retrieval-engineering" / "labs"
sys.path[:0] = [str(LABS / "_shared")] + [str(HERE.parent / d) for d in
                                          ("lab-a-lexical-vs-dense", "lab-b-hnsw-filters", "lab-c-fusion-rerank")]
from bm25 import BM25Index  # noqa: E402
from dense import exact_search, normalize  # noqa: E402
from filtered import ann_recall, exact_filtered, filtered_search  # noqa: E402
from fusion import rrf  # noqa: E402
from hnsw_search import search_layer  # noqa: E402
from hnswgraph import build_graph  # noqa: E402
from rerank import maxsim, rerank, rerank_cost  # noqa: E402
from toycorpus import make_docs, make_queries  # noqa: E402
from toyencoder import glossary_encoder  # noqa: E402

NEW = 60           # the newest articles, missing on a stale replica
K = 10
RELEASES = {       # rerank depth, filter policy, replicas (of 3) that lag
    "current": {"depth": 0, "policy": "guarded", "stale_replicas": 0},
    "deep-rerank": {"depth": 100, "policy": "guarded", "stale_replicas": 0},
    "post-filter": {"depth": 50, "policy": "post", "stale_replicas": 0},
    "reindex": {"depth": 50, "policy": "guarded", "stale_replicas": 1},
}

docs = make_docs(600, seed=20)
by_id, num = {d.id: d for d in docs}, {d.id: i for i, d in enumerate(docs)}
old = docs[:-NEW]
enc = glossary_encoder(32)
tok = {d.id: enc.encode_tokens(d.text) for d in docs}


def build(ds):
    ix = BM25Index()
    for d in ds:
        ix.add(d.id, d.text)
    X = normalize(enc.encode([d.text for d in ds]))
    return {"docs": ds, "bm25": ix, "X": X, "graph": build_graph(X, search_layer, M=8)}


full, stale = build(docs), build(old)


def answer(rel, idx, text, tenant):
    """(top K numbers, service ms, ANN recall or None). tenant None = offline exact setting."""
    cfg, ids = RELEASES[rel], [d.id for d in idx["docs"]]
    q = normalize(enc.encode([text])[0])
    recall, work = None, len(ids)
    allowed = {i for i, d in enumerate(idx["docs"]) if tenant is None or d.tenant == tenant}
    lex = [d for d, _ in idx["bm25"].search(text, len(ids))]
    if not np.any(q):
        dense = []
    elif tenant is None:
        dense = [d for d, _ in exact_search(q, idx["X"], ids, 100)]
    else:
        f = filtered_search(idx["graph"], q, 50, 50, allowed, cfg["policy"], oversample=1)
        dense, work = [ids[i] for i in f.ids], f.work
        recall = ann_recall(f.ids, exact_filtered(idx["graph"], q, 50, allowed).ids)
    if cfg["policy"] == "post" and tenant is not None:      # both branches filter after their top 50
        lex = lex[:50]
    lex = [d for d in lex if num[d] in allowed][:100]
    cand = [d for d, _ in rrf([lex, dense], c=1)]
    Q = enc.encode_tokens(text)
    cand = rerank(cand, lambda d: maxsim(Q, tok[d]), cfg["depth"])
    c = rerank_cost([len(tok[d]) for d in cand[:cfg["depth"]]], 16, 512)
    ms = 3.0 + 0.002 * work + 1.0 * c["batches"] + 6.0 * c["padded_tokens"] / 1000
    return [num[d] for d in cand[:K]], round(ms, 2), None if recall is None else round(recall, 3)


rng = np.random.default_rng(21)
pool = [("identifier", q) for q in make_queries(old, 30, 22, ("identifier",))]
pool += [("semantic", q) for q in make_queries(old, 15, 23, ("paraphrase", "multilingual"))]
pool += [("rare_tenant", q) for q in make_queries([d for d in old if d.tenant in ("t5", "t6", "t7")], 30, 24, ("paraphrase",))]
pool += [("fresh", q) for q in make_queries(docs[-NEW:], 30, 25, ("keyword",))]
queries = []
for n, (name, q) in enumerate(pool):
    # grades over the whole corpus, not only the subset the query was drawn from
    if name == "identifier":
        code = q.text.split()[0]
        grades = {d.id: 2 if d.topic[0] == q.topic[0] else 1 for d in docs if d.code == code}
    else:
        grades = {d.id: 2 if d.topic == q.topic else 1 for d in docs if q.topic in (d.topic, d.aside)}
    good = [i for i, g in q.grades.items() if g == 2 and (name != "rare_tenant" or by_id[i].tenant in ("t5", "t6", "t7"))]
    tenant = by_id[good[int(rng.integers(len(good)))]].tenant
    queries.append((name, q.text, tenant, grades))
for i in range(30):                                        # product codes that do not exist
    queries.append(("no_relevant", f"yy-{100 + i} crash", f"t{i % 8}", {}))

out = {"note": "Synthetic. Built by make_fixture.py in the instructor tree. Times are assumed costs, not measurements.",
       "k": K, "releases": {r: {"stale_replicas": c["stale_replicas"]} for r, c in RELEASES.items()}, "queries": []}
for n, (name, text, tenant, grades) in enumerate(queries):
    rec = {"id": f"q{n:03d}", "slice": name, "text": text, "tenant": tenant,
           "offline_grades": {num[d]: g for d, g in grades.items()},
           "served_grades": {num[d]: g for d, g in grades.items() if by_id[d].tenant == tenant}, "runs": {}}
    for r in RELEASES:
        off, _, _ = answer(r, full, text, None)
        cur, ms, rc = answer(r, full, text, tenant)
        rec["runs"][r] = {"offline": off, "served": cur, "ms": ms, "ann_recall": rc}
        if RELEASES[r]["stale_replicas"]:
            rec["runs"][r]["stale"] = answer(r, stale, text, tenant)[0]
    out["queries"].append(rec)
path = LABS / "lab-d-loaded-release" / "fixtures" / "releases.json"
head = json.dumps({k: v for k, v in out.items() if k != "queries"})[:-1]
path.write_text(head + ', "queries": [\n' + ",\n".join(json.dumps(q, separators=(",", ":")) for q in out["queries"]) + "\n]}\n")
print(path, path.stat().st_size, "bytes")
