"""Lab B experiment: opportunity versus selection, by width, stratum and sampling protocol.

    python experiments/run_passk.py --lam 0.01 --temperature 1.0 --tie wrong
lam: accuracy given up per extra candidate. Choose it BEFORE you run.
"""
import argparse
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from dependence import answer_entropy, correctness_correlation, duplicate_rate, evaluate, wrong_agreement  # noqa: E402
from solver import PROTOCOLS, STRATA, make_items, sample  # noqa: E402
from voting import normalize, plurality  # noqa: E402
from workpath import makespan, total_work  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=0.01)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--tie", choices=("wrong", "first"), default="wrong")
ap.add_argument("--items", type=int, default=150, help="items per stratum")
ap.add_argument("--raw-all", action="store_true", help="write every raw row; the default keeps a subset")
args = ap.parse_args()
N, WIDTHS = 15, (1, 3, 5, 9, 15)
NORMALIZERS = {"yours": normalize, "strip-only": lambda t: t.strip(),
               "digits-only": lambda t: "".join(ch for ch in t if ch.isdigit()) or None}


def boot(x, seed=0):
    """95% percentile interval of the mean of x; x has one value per item."""
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(1000, len(x)))
    return [float(v) for v in np.quantile(x[idx].mean(axis=1), [.025, .975])]


items, raw, out = make_items(args.items), [], []
for protocol in PROTOCOLS:
    cands = {i.item_id: sample(i, N, protocol=protocol, temperature=args.temperature) for i in items}
    raw += [{"protocol": protocol, "item": i.item_id, "stratum": i.stratum, "gold": i.gold, "index": c.index,
             "seed": list(c.seed), "text": c.text, "answer": normalize(c.text), "tokens": c.tokens,
             "correct": normalize(c.text) == i.gold} for i in items for c in cands[i.item_id]]
    for norm_name, norm in NORMALIZERS.items():
        if norm_name != "yours" and protocol != "independent":
            continue
        rows = [{"item": i.item_id, "stratum": i.stratum, "gold": i.gold,
                 "answers": [norm(c.text) for c in cands[i.item_id]]} for i in items]
        for stratum in ("all", *STRATA):
            t = [r for r in rows if stratum in ("all", r["stratum"])]
            dep = {"correlation": correctness_correlation(t), "wrong_agreement": wrong_agreement(t),
                   "entropy_bits": float(np.mean([answer_entropy(r["answers"]) for r in t])),
                   "duplicate_rate": float(np.mean([duplicate_rate(r["answers"]) for r in t]))}
            show = stratum == "all" or (protocol == "independent" and norm_name == "yours")  # all rows go to result.yaml
            if show:
                print(f"\n{protocol} / normalizer={norm_name} / {stratum}: " +
                      " ".join(f"{k}={v:.2f}" for k, v in dep.items() if v is not None))
            for k in WIDTHS:
                e = evaluate(t, k, args.tie)
                right = [[plurality(r["answers"][:w], args.tie) == r["gold"] for r in t] for w in (1, k)]
                net = np.subtract(right[1], right[0], dtype=float) - args.lam * (k - 1)
                secs = [[c.seconds for c in cands[r["item"]][:k]] for r in t]
                row = {"protocol": protocol, "normalizer": norm_name, "stratum": stratum, **e, **dep,
                       "net_utility_vs_direct": float(net.mean()), "net_ci": boot(net),
                       "work_s": float(np.mean([total_work(s) for s in secs])),
                       "path_s_all_parallel": float(np.mean([makespan(s, k) for s in secs])),
                       "path_s_2_workers": float(np.mean([makespan(s, 2) for s in secs]))}
                out.append(row)
                if not show:
                    continue
                print(f"  k={k:2d} single={e['single']:.2f} pass@k={e['pass_at_k']:.2f} pooled_iid={e['pooled_iid']:.2f} "
                      f"oracle={e['oracle']:.2f} selected={e['selected']:.2f} net={row['net_utility_vs_direct']:+.3f} "
                      f"[{row['net_ci'][0]:+.3f},{row['net_ci'][1]:+.3f}] work={row['work_s']:.1f}s "
                      f"path={row['path_s_all_parallel']:.1f}s")

if not args.raw_all:
    raw = [r for r in raw if r["item"] % 4 == 0]  # aggregates above use every item
path = labkit.write_run(LAB, "passk", raw, {
    "question": "When does a wider candidate set raise selected accuracy, and not only oracle opportunity?",
    "workload": {"items_per_stratum": args.items, "n": N, "temperature": args.temperature, "tie": args.tie,
                 "lam_per_candidate": args.lam},
    "aggregated_metrics": {"rows": out},
    "confidence": {"method": "percentile bootstrap over items, paired with k=1", "confidence_level": 0.95,
                   "intervals": {}},
    "known_limitations": ["synthetic solver: the strata and their logits were chosen by the author",
                          "raw.jsonl holds every fourth item unless --raw-all; aggregates use all items",
                          "simulated seconds, no queueing"],
})
print(f"\nwrote {len(raw)} rows to {path}")
