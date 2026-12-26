"""Lab B experiment: search effort, filters, load, and lifecycle on a small HNSW graph.

    python experiments/run_phase_map.py
Work is counted in distance evaluations. The load part turns work into time with an
ASSUMED cost (see US_PER_EVAL), so its milliseconds are a simulation.
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from filtered import ann_recall, exact_filtered, filtered_search  # noqa: E402
from hnsw_search import search, search_layer  # noqa: E402
from hnswgraph import HNSWGraph, allowed_nodes, build_graph, clustered_vectors  # noqa: E402
from lifecycle import Replica, audit_results, converged  # noqa: E402
from queuesim import poisson_arrivals, simulate  # noqa: E402

K = 10
US_PER_EVAL, FIXED_US = 5.0, 200.0     # assumed service cost, not measured
rows, agg = [], {}


def r3(x):
    return round(float(x), 3)


print("1. Build and search effort (no filter)")
agg["effort"] = []
graphs = {}
for n in (500, 2000):
    X, Q, _, _, relevant = clustered_vectors(n=n, n_queries=60)
    for M in ((8,) if n == 500 else (4, 8, 16)):
        g = graphs[n, M] = build_graph(X, search_layer, M=M)
        truth = [exact_filtered(g, q, K, set(range(n))).ids for q in Q]
        exact_rel = np.mean([len(set(t) & rel) / K for t, rel in zip(truth, relevant)])
        for ef in (10, 20, 40, 80, 160):
            res = [search(g, q, K, ef) for q in Q]
            ann = [ann_recall([i for _, i in r.hits], t) for r, t in zip(res, truth)]
            rel = [len({i for _, i in r.hits} & s) / K for r, s in zip(res, relevant)]
            rows += [{"part": "effort", "n": n, "M": M, "ef": ef, "query": i, "ann_recall": a, "relevant_recall": b,
                      "work": r.visited} for i, (a, b, r) in enumerate(zip(ann, rel, res))]
            row = {"n": n, "M": M, "ef": ef, "ann_recall": r3(np.mean(ann)), "relevant_recall": r3(np.mean(rel)),
                   "exact_relevant_recall": r3(exact_rel), "mean_work": r3(np.mean([r.visited for r in res])),
                   "build_work_per_insert": r3(g.build_visits / n), "bytes_per_vector": r3(g.memory_bytes() / n)}
            agg["effort"].append(row)
            print("  ", row)

print("\n2. Filter phase map (n=2000, M=8, ef=40)")
X, Q, *_ = clustered_vectors(n=2000, n_queries=60)
g = graphs[2000, 8]
agg["filters"], work_by = [], {}
for corr in ("random", "near", "far"):
    for sel in (0.5, 0.2, 0.05, 0.01, 0.004):
        allowed = [allowed_nodes(X, q, sel, corr, i) for i, q in enumerate(Q)]
        truth = [exact_filtered(g, q, K, a) for q, a in zip(Q, allowed)]
        for policy in ("post", "walk", "guarded"):
            res = [filtered_search(g, q, K, 40, a, policy) for q, a in zip(Q, allowed)]
            rec = [ann_recall(r.ids, t.ids) for r, t in zip(res, truth)]
            work_by[corr, sel, policy] = [r.work for r in res]
            rows += [{"part": "filter", "correlation": corr, "selectivity": sel, "policy": policy, "query": i,
                      "ann_recall": a, "work": r.work, "fallback": r.fallback, "returned": len(r.ids)}
                     for i, (a, r) in enumerate(zip(rec, res))]
            row = {"correlation": corr, "selectivity": sel, "policy": policy, "ann_recall": r3(np.mean(rec)),
                   "mean_work": r3(np.mean([r.work for r in res])), "p95_work": int(np.quantile([r.work for r in res], 0.95, method="higher")),
                   "exact_work": len(allowed[0]), "fallback_rate": r3(np.mean([r.fallback for r in res])),
                   "short_answers": sum(len(r.ids) < min(K, len(a)) for r, a in zip(res, allowed)),
                   "acl_violations": sum(len(set(r.ids) - a) for r, a in zip(res, allowed))}
            agg["filters"].append(row)
            print("  ", row)

print("\n3. Open-loop load, SIMULATED time (4 servers, guarded policy)")
agg["load"] = []
plain = [r.visited for r in (search(g, q, K, 40) for q in Q)]
for share in (0.0, 0.3):
    rng = np.random.default_rng(1)
    hard = work_by["random", 0.2, "guarded"]
    work = [hard[i % 60] if rng.random() < share else plain[i % 60] for i in range(4000)]
    for rate in (500, 1500, 2500):
        rec = simulate(poisson_arrivals(rate, 4000, seed=2), [(FIXED_US + US_PER_EVAL * w) / 1000 for w in work], servers=4)
        lat = [r["latency_ms"] for r in rec]
        row = {"filtered_share": share, "offered_per_s": rate, "mean_work": r3(np.mean(work)),
               "p50_ms": r3(np.quantile(lat, 0.5)), "p99_ms": r3(np.quantile(lat, 0.99))}
        agg["load"].append(row)
        rows.append({"part": "load", **row})
        print("  ", row)

print("\n4. Churn: delete, update, rebuild (n=1000)")
agg["churn"] = []
X, Q, *_ = clustered_vectors(n=2000, n_queries=60, seed=3)
rep = Replica(lambda: HNSWGraph(X.shape[1], search_layer, M=8))
live, log, rng = {}, [], np.random.default_rng(4)


def write(kind, i, v=None):
    log.append({"rev": len(log) + 1, "kind": kind, "id": i, "vector": v})
    live.pop(i, None)
    if kind == "put":
        live[i] = v
    rep.apply(log[-1])


def measure(label):
    ids = sorted(live)
    V = np.array([live[i] for i in ids])
    rec, work = [], []
    for q in Q:
        d = np.linalg.norm(V - q, axis=1)
        got, w = rep.search(q, K, 20)
        rec.append(ann_recall(got, [ids[j] for j in np.lexsort((ids, d))[:K]]))
        work.append(w)
    row = {"state": label, "live": len(live), "dead_fraction": r3(rep.dead_fraction), "ann_recall": r3(np.mean(rec)),
           "mean_work": r3(np.mean(work)), "graph_bytes": rep.graph.memory_bytes()}
    agg["churn"].append(row)
    rows.append({"part": "churn", **row})
    print("  ", row)


for i in range(1000):
    write("put", f"a{i:04d}", X[i])
measure("fresh")
for step in range(3):
    ids = sorted(live)
    for i in rng.choice(ids, 250, replace=False):
        write("delete", str(i))
    for j in range(250):
        write("put", f"b{step}{j:03d}", X[1000 + 250 * step + j])
    measure(f"after {250 * (step + 1)} deletes and inserts")
rep.rebuild()
measure("rebuilt")

print("\n5. Replica lag and revoked access")
lag_log = [{"rev": i + 1, "kind": "put", "id": f"a{i:04d}", "vector": X[i]} for i in range(500)]
drop = [f"a{i:04d}" for i in range(0, 500, 5)]
lag_log += [{"rev": 501 + j, "kind": "delete", "id": i} for j, i in enumerate(drop)]
new_live = {f"a{i:04d}" for i in range(500)} - set(drop)
allowed_now = {i for i in new_live if int(i[1:]) % 7}          # access to every 7th was just revoked
allowed_cached = new_live | set(drop)                          # what the stale caller still sends
agg["lag"] = []
for lag in (0, 50, 100):
    r = Replica(lambda: HNSWGraph(X.shape[1], search_layer, M=8))
    for op in lag_log[:len(lag_log) - lag]:
        r.apply(op)
    for name, acl in (("current ACL", allowed_now), ("cached ACL", allowed_cached)):
        bad = [audit_results(r.search(q, K, 40, allowed_ids=acl)[0], new_live, allowed_now) for q in Q]
        row = {"lag_ops": lag, "acl": name, "converged": converged([r], len(lag_log)),
               "queries": len(Q), "queries_with_deleted": sum(bool(b["deleted"]) for b in bad),
               "queries_with_unauthorized": sum(bool(b["unauthorized"]) for b in bad)}
        agg["lag"].append(row)
        rows.append({"part": "lag", **row})
        print("  ", row)

path = labkit.write_run(LAB, "phase-map", rows, {
    "question": "Is there one search setting that is best across effort, filter, load and lifecycle conditions?",
    "workload": {"configuration": "clustered_vectors dim=16, n=500/1000/2000, 60 queries", "k": K},
    "aggregated_metrics": agg,
    "known_limitations": ["at most 2000 vectors: exact scans are cheap here, so fallback looks better than at scale",
                          "time in part 3 is simulated from an assumed cost per distance evaluation",
                          "one graph seed per setting"]})
print(f"wrote {len(rows)} rows to {path}")
