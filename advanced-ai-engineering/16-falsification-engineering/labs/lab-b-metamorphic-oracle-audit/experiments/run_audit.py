"""Lab B experiment: audit every relation across releases, index modes and repeats.

Writes results/<stamp>-audit/{raw.jsonl,result.yaml}.
    python experiments/run_audit.py
    LAB_IMPL=solution python experiments/run_audit.py
"""
import pathlib
import sys
import time
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import relations as rel  # noqa: E402
from retrieval import gen_request, manifest, search  # noqa: E402

N = 200
rows, summary = [], {}


def audit(name, seed, **kw):
    rng = np.random.default_rng(seed)
    verdicts, raw, truth_broken = Counter(), 0, 0
    start = time.perf_counter()
    for _ in range(N):
        src = gen_request(rng, **kw)
        fol = rel.followup(name, src, rng)
        verdicts[rel.adjudicate(name, src, fol, search)[0]] += 1
        raw += rel.adjudicate(name, src, fol, search, validate_inputs=False)[0] == rel.VIOLATION
    return {"relation": name, "n": N, "verdicts": dict(verdicts), "raw_violations_without_validator": raw,
            "seconds": round(time.perf_counter() - start, 3), **{k: v for k, v in kw.items()}}


for scorer in ("v1", "v2", "v3"):
    for name in rel.NAMES:
        row = audit(name, seed=1, scorer=scorer)
        rows.append({"part": "release", **row})
        summary[f"{scorer}/{name}"] = {**row["verdicts"], "raw": row["raw_violations_without_validator"]}

# Approximate index: the same MR-K pairs, five index seeds (the stochastic repeat).
for seed in range(5):
    row = audit("MR-K", seed=2, mode="ann", index_seed=seed)
    rows.append({"part": "ann", **row})
    summary[f"ann/index_seed_{seed}"] = {**row["verdicts"], "raw": row["raw_violations_without_validator"]}

# A manifest that lies: the run was approximate but says "exact".
rng = np.random.default_rng(2)
lied = Counter()
for _ in range(N):
    src = gen_request(rng, mode="ann")
    fol = rel.followup("MR-K", src, rng)
    a = {**manifest(src), "mode": "exact", "ranking": search(src)}
    b = {**manifest(fol), "mode": "exact", "ranking": search(fol)}
    verdict, notes = rel.check_mr_k(a, b)
    lied[verdict] += 1
    lied["nested_prefix_false"] += "nested_prefix=False" in notes
summary["ann_labelled_exact"] = dict(lied)

for key, value in summary.items():
    print(key, value)
path = labkit.write_run(LAB, "audit", rows, {
    "question": "How many raw violations does input-relation validation remove, and what survives it?",
    "workload": {"configuration": f"{N} synthetic requests per cell; 40 docs, 24-term vocabulary"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy retriever and toy approximate index, not HNSW",
                          "relevance labels are rule-based, not human judgements", "no model judge"],
})
print(f"wrote {len(rows)} rows to {path}")
