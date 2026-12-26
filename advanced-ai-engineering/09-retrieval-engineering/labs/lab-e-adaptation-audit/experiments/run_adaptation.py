"""Lab E experiment: a real but very small adaptation run, evaluated with exact search.

    python experiments/run_adaptation.py
The encoder is a table of word vectors, the teacher is simulated from hidden grades.
"""
import pathlib
import statistics
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-lexical-vs-dense", "lab-d-loaded-release")
from bm25 import BM25Index  # noqa: E402
from dense import exact_search  # noqa: E402
from evaluate import paired_bootstrap  # noqa: E402
from holdout import expand_judgments, hole_at_k, split_violations  # noqa: E402
from ir_metrics import ndcg_at_k, recall_at_k  # noqa: E402
from losses import info_nce, margin_mse, p_any_false_negative  # noqa: E402
from negatives import audit_by_rank, candidate_mask, mine_hard, percpos_keep  # noqa: E402
from toyadapt import make_adapt_world, teacher_scores, train_encoder  # noqa: E402

K, B, N_NEG, STEPS, SCALE, DEPTH = 10, 16, 3, 400, 20.0, 30
SEEDS = (0, 1, 2)
OOD_MARGIN = 0.05            # declared before the run: largest acceptable general-domain loss
ARMS = ("random", "hard", "hard-filtered", "hard-audited", "margin-mse")
rows, agg = [], {"arms": {}, "audit": []}
per = {}                     # (arm, metric) -> {seed:query -> value}


def rank(enc, queries, docs, doc_enc=None):
    ids = [d.id for d in docs]
    X = (doc_enc or enc).encode([d.text for d in docs])
    return {q.id: [i for i, _ in exact_search(v, X, ids, 50)] for q, v in zip(queries, enc.encode([q.text for q in queries]))}


def put(arm, metric, seed, values):
    per.setdefault((arm, metric), {}).update({f"{seed}:{q}": v for q, v in values.items()})
    rows.extend({"seed": seed, "arm": arm, "metric": metric, "query": q, "value": v} for q, v in values.items())


for seed in SEEDS:
    w = make_adapt_world(seed)
    row_of = {d.id: i for i, d in enumerate(w.docs)}
    leaks = split_violations(*[[{"id": q.id, "text": q.text} for q in part] for part in (w.train, w.test)], used_for_tuning=[])
    print(f"seed {seed}: split violations {leaks}; train/dev/test topics are disjoint: "
          f"{not ({q.topic for q in w.train} & {q.topic for q in w.dev + w.test})}")
    known = [{p} for p in w.train_positive]                    # one label per query, as in practice
    truth = [q.grades for q in w.train]                        # only the audit may look here
    T = teacher_scores(w, seed)
    ranked = list(rank(w.encoder, w.train, w.docs).values())
    mined = [mine_hard(r, known[i], {}, 0, DEPTH) for i, r in enumerate(ranked)]
    audit = audit_by_rank(mined, lambda q, d: d in truth[q], [0, 3, 10, DEPTH], 200, seed)
    agg["audit"].append(audit)
    print("   false negatives in mined lists by rank:", [(a["ranks"], round(a["rate"], 3)) for a in audit])

    def teacher_filter(i, docs):
        s = [T[i, row_of[d]] for d in docs]
        return [docs[j] for j in percpos_keep(T[i, row_of[w.train_positive[i]]], s)]

    pools = {"random": [[d.id for d in w.docs if d.id not in known[i]] for i in range(len(w.train))],
             "hard": [m[:10] for m in mined],
             "hard-filtered": [teacher_filter(i, m)[:10] for i, m in enumerate(mined)],
             "hard-audited": [[d for d in m if d not in truth[i]][:10] for i, m in enumerate(mined)]}
    pools["margin-mse"] = pools["hard"]                        # same candidates, graded by the teacher
    encoders, cost = {"none": w.encoder}, {}
    for arm in ARMS:
        rng = np.random.default_rng(1000 + seed)               # same query order in every arm
        batches = []
        for _ in range(STEPS):
            qi = rng.choice(len(w.train), B, replace=False)
            neg = [row_of[pools[arm][i][j]] for i in qi for j in rng.choice(len(pools[arm][i]), N_NEG, replace=len(pools[arm][i]) < N_NEG)]
            batches.append((qi, np.array([row_of[w.train_positive[i]] for i in qi] + neg)))

        def contrastive(S, qi, di):
            mask = candidate_mask([w.docs[d].id for d in di], range(len(qi)), [known[i] for i in qi], {})
            loss, grad, _ = info_nce(S, range(len(qi)), SCALE, mask)
            return loss, grad

        def margins(S, qi, di):
            r, c = np.repeat(np.arange(B), N_NEG), B + np.arange(B * N_NEG)
            loss, gp, gn = margin_mse(S[r, r], S[r, c], T[qi[r], di[r]], T[qi[r], di[c]])
            G = np.zeros_like(S)
            np.add.at(G, (r, r), gp)
            np.add.at(G, (r, c), gn)
            return loss, G

        t0 = time.perf_counter()
        encoders[arm], losses = train_encoder(w, margins if arm == "margin-mse" else contrastive, batches)
        cost[arm] = {"train_seconds": round(time.perf_counter() - t0, 2), "loss_first20": round(statistics.fmean(losses[:20]), 3),
                     "loss_last20": round(statistics.fmean(losses[-20:]), 3), "articles_to_reencode": len(w.docs)}

    # Judgment pool from the old systems only: BM25 and the starting encoder.
    ix = BM25Index()
    for d in w.docs:
        ix.add(d.id, d.text)
    lex = {q.id: [d for d, _ in ix.search(q.text, 50)] for q in w.test}
    grades = {q.id: q.grades for q in w.test}
    runs = {arm: rank(e, w.test, w.docs) for arm, e in encoders.items()}
    judge = lambda q, d: grades[q].get(d, 0)                   # noqa: E731
    old_pool = expand_judgments({q: {} for q in grades}, [lex, runs["none"]], judge, K)
    new_pool = expand_judgments(old_pool, list(runs.values()), judge, K)
    for arm, enc in encoders.items():
        r = runs[arm]
        put(arm, "ndcg", seed, {q: ndcg_at_k(r[q], grades[q], K) for q in grades})
        put(arm, "recall50", seed, {q: recall_at_k(r[q], grades[q], 50) for q in grades})
        put(arm, "ndcg_old_pool", seed, {q: ndcg_at_k(r[q], old_pool[q], K) for q in grades})
        put(arm, "ndcg_new_pool", seed, {q: ndcg_at_k(r[q], new_pool[q], K) for q in grades})
        put(arm, "hole_old_pool", seed, {q: hole_at_k(r[q], old_pool[q], K) for q in grades})
        put(arm, "ndcg_dev", seed, {q.id: ndcg_at_k(x, q.grades, K) for q, x in zip(w.dev, rank(enc, w.dev, w.docs).values())})
        put(arm, "ndcg_ood", seed, {q.id: ndcg_at_k(x, q.grades, K) for q, x in zip(w.ood, rank(enc, w.ood, w.ood_docs).values())})
        X, col = enc.encode([d.text for d in w.docs]), row_of
        fixed = {q.id: [i for i, _ in exact_search(enc.encode([q.text])[0], X[[col[d] for d in lex[q.id]]], lex[q.id], K)] for q in w.test}
        put(arm, "ndcg_fixed_bm25_pool", seed, {q: ndcg_at_k(fixed[q], grades[q], K) for q in grades})
        put(arm, "ndcg_new_query_old_index", seed, {q: ndcg_at_k(x, grades[q], K) for q, x in rank(enc, w.test, w.docs, w.encoder).items()})
    agg.setdefault("cost", []).append(cost)

METRICS = ("ndcg", "recall50", "ndcg_ood", "ndcg_dev", "ndcg_old_pool", "ndcg_new_pool", "hole_old_pool", "ndcg_fixed_bm25_pool", "ndcg_new_query_old_index")
print(f"\n1. Exact search, held-out topics, {len(SEEDS)} worlds x 90 queries (means)")
print(f"   {'arm':15s}" + "".join(f"{m.replace('ndcg_fixed_bm25_pool', 'bm25_top50_pool').replace('ndcg_new_query_old_index', 'old_doc_vectors'):>16s}" for m in METRICS))
for arm in ("none", *ARMS):
    means = {m: statistics.fmean(v for v in per[arm, m].values() if v is not None) for m in METRICS}
    agg["arms"][arm] = {m: round(v, 3) for m, v in means.items()}
    print(f"   {arm:15s}" + "".join(f"{means[m]:16.3f}" for m in METRICS))
print("   cost, seed 0:", agg["cost"][0])

print("\n2. Paired differences in nDCG@10, 95% bootstrap interval over queries")
agg["paired"] = {}
for a, b, m in [("none", "random", "ndcg"), ("random", "hard", "ndcg"), ("random", "hard-filtered", "ndcg"), ("random", "hard-audited", "ndcg"),
                ("hard", "hard-audited", "ndcg"), ("random", "margin-mse", "ndcg"), ("random", "hard-audited", "ndcg_old_pool"), ("random", "hard-audited", "ndcg_new_pool"),
                ("none", "random", "ndcg_ood"), ("none", "hard-audited", "ndcg_ood"), ("none", "margin-mse", "ndcg_ood")]:
    d = paired_bootstrap(per[a, m], per[b, m])
    agg["paired"][f"{b} - {a} ({m})"] = {k: round(v, 4) for k, v in d.items()}
    print(f"   {b + ' - ' + a:28s}{m:16s}{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
g, o = agg["paired"]["hard-audited - random (ndcg)"], agg["paired"]["hard-audited - none (ndcg_ood)"]
agg["hypothesis"] = {"gain_supported": g["lo"] > 0, "ood_within_margin": o["lo"] >= -OOD_MARGIN, "ood_margin": OOD_MARGIN}
print("   hypothesis:", agg["hypothesis"])

print("\n3. Injected faults: one query, positive 0.7, competitors 0.5 / 0.3 / 0.6, scale 20")
base = [0.7, 0.5, 0.3, 0.6]
agg["faults"] = {}
for name, s, ids in (("clean", base, "pabc"), ("duplicate of the positive", base + [0.7], "pabcp")):
    for masked in (False, True):
        M = candidate_mask(list(ids), [0], [{"p"}], {}) if masked else None
        loss, grad, _ = info_nce([s], [0], 20.0, M)
        agg["faults"][f"{name}, masked={masked}"] = {"loss": round(loss, 4), "grad": np.round(grad[0], 3).tolist()}
for scale in (5.0, 20.0, 50.0):
    _, grad, _ = info_nce([base], [0], scale)
    agg["faults"][f"share of the push on 0.6, scale {scale:.0f}"] = round(float(grad[0, 3] / grad[0, 1:].sum()), 3)
for k, v in agg["faults"].items():
    print("  ", k, v)
f = statistics.fmean(a[1]["rate"] for a in agg["audit"])
print(f"   audited false-negative rate at ranks 4-10: {f:.3f} -> P(any in {N_NEG}) = {p_any_false_negative(f, N_NEG):.3f} if independent")

path = labkit.write_run(LAB, "adaptation", rows, {
    "question": "Do audited hard negatives beat random negatives on held-out topics without hurting the general domain?",
    "workload": {"batch": B, "explicit_negatives": N_NEG, "steps": STEPS, "scale": SCALE, "mining_depth": DEPTH, "seeds": list(SEEDS)},
    "aggregated_metrics": agg,
    "confidence": {"method": "paired percentile bootstrap over queries pooled across worlds", "confidence_level": 0.95, "intervals": "see paired"},
    "known_limitations": ["word-vector encoder on a synthetic corpus", "simulated teacher and simulated human labels",
                          "one training run per arm and world", "target corpus text was visible (transductive vocabulary)"]})
print(f"wrote {len(rows)} rows to {path}")
