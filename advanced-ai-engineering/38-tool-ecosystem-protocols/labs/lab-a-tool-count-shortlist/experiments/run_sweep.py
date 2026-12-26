"""LAB A sweep: N x K x catalog x description variant, on CPU.

The recall@K numbers are BM25 measurements on a synthetic catalog. The choice,
argument, and end-to-end numbers come from the toy chooser and are a SIMULATION.
    python experiments/run_sweep.py
    LAB_IMPL=solution python experiments/run_sweep.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

sys.path.insert(0, str(LAB / "fixtures"))
labkit.use_impl(LAB)
from budget import adoption_net, bor  # noqa: E402
from catalog import build_catalog, count_tokens, make_episodes, toy_chooser  # noqa: E402
from evaluate import decompose, knee, paired, run_episodes  # noqa: E402
from retriever import BM25  # noqa: E402

NS, KS, SEEDS = (5, 10, 20, 40, 80, 160), (None, 3, 7, 15, 50), range(8)
chooser = toy_chooser()


def run(kind, variant, n, k):
    cat = build_catalog(kind, variant)
    rows = []
    for seed in SEEDS:
        tools, eps = make_episodes(cat, n, seed)
        short = None if k is None else (lambda q, r=BM25(tools), k=k: r.shortlist(q, k))
        rows += run_episodes(tools, eps, chooser, short, count_tokens)
    return rows


cells, all_rows = [], {}
for kind in ("distinct", "neardup"):
    for variant in ("original", "compact", "full"):
        for n in NS:
            for k in KS:
                rows = run(kind, variant, n, k)
                all_rows[kind, variant, n, k] = rows
                c = {"catalog": kind, "variant": variant, "N": n, "K": k or "all", **decompose(rows)}
                c["bor_bits"] = bor(c["recall"], k, n) if k and k < n and c["recall"] else None
                cells.append(c)


def cell(kind, variant, n, k):
    return next(c for c in cells if (c["catalog"], c["variant"], c["N"], c["K"]) == (kind, variant, n, k or "all"))


print("recall@K, original descriptions (BM25, synthetic text)")
for kind in ("distinct", "neardup"):
    for k in (3, 7, 15, 50):
        print(f"  {kind:8s} K={k:2d}: " + " ".join(f"N{n}={cell(kind, 'original', n, k)['recall']:.2f}" for n in NS))

print("SIMULATED end-to-end accuracy, all tools loaded (toy chooser)")
knees = {}
for kind in ("distinct", "neardup"):
    acc = {n: cell(kind, "original", n, None)["end_to_end"] for n in NS}
    knees[kind] = knee(acc, 0.05)
    print(f"  {kind}: " + " ".join(f"N{n}={a:.2f}" for n, a in acc.items()), f"knee(tol 0.05)={knees[kind]}")

# Description variants at N=40, all tools loaded. Value inputs are the synthetic
# ones from Lesson 38.1; delta_steps is set to 0 because nothing here runs steps.
adoption = []
for kind in ("distinct", "neardup"):
    base = all_rows[kind, "original", 40, None]
    for variant in ("compact", "full"):
        other = all_rows[kind, variant, 40, None]
        p = paired(base, other)
        dc = decompose(other)["mean_c_tools"] - decompose(base)["mean_c_tools"]
        net = adoption_net(p["delta"], 2.0, 0.0, 0.004, dc, 3e-6, 10)
        rec = cell(kind, variant, 40, 7)["recall"] - cell(kind, "original", 40, 7)["recall"]
        adoption.append({"catalog": kind, "variant": variant, **p, "added_tokens_per_call": dc,
                         "recall7_gain": rec, "net_usd_simulated": net})
        print("adoption", adoption[-1])

path = labkit.write_run(LAB, "sweep", cells, {
    "question": "How do recall@K and tool-block tokens move with N, K, catalog, and description variant?",
    "workload": {"seeds": list(SEEDS), "N": list(NS), "K": ["all", 3, 7, 15, 50], "retriever": "BM25"},
    "aggregated_metrics": {"knees_simulated": knees, "adoption": adoption},
    "known_limitations": ["synthetic catalog and queries", "choice and accuracy come from a toy chooser, not a model",
                          "token counts are a word/punctuation proxy"],
})
print(f"wrote {len(cells)} rows to {path}")
