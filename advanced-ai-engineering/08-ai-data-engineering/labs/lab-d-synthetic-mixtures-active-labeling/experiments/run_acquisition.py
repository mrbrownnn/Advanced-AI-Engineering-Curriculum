"""Lab D, part 2: query strategies at equal annotation minutes.

    python experiments/run_acquisition.py [seeds]
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import acquisition as A  # noqa: E402
from world import Classifier, draw, minutes, true_p, votes  # noqa: E402

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ROUND_MIN, ROUNDS, INIT = 40.0, 8, 12
# pool junk share, holdout rare share, start from a one-sided first sample?
WORKLOADS = {"clean pool": (0.0, 0.05, False), "junk in the pool": (0.25, 0.05, False),
             "bad start": (0.0, 0.05, True), "holdout shifted to rare": (0.0, 0.30, False)}
STRATEGIES = ("random", "uncertain", "diverse")


def money(mins):
    """Items over 2.5 minutes go to an expert at 60 per hour, the others cost 30 per hour."""
    return float((mins / 60 * np.where(mins > 2.5, 60, 30)).sum())


rows = []
for name, (junk, rare, bad_start) in WORKLOADS.items():
    for seed in range(SEEDS):
        for strategy in STRATEGIES:
            rng = np.random.default_rng([seed, 5])                # same pool, holdout and start for all strategies
            x, s = draw(rng, 1500, junk=junk)
            latent = (rng.random(1500) < true_p(x)).astype(int)
            hx, hs = draw(rng, 5000, rare=rare)
            hy = rng.random(5000) < true_p(hx)
            mins, ballots = minutes(x), votes(rng, x, latent)
            start = np.flatnonzero((np.abs(x[:, 0]) > 1.0) & (x[:, 1] < 0)) if bad_start else np.arange(1500)
            todo = list(rng.choice(start, INIT, replace=False))
            asked, xs, ys = set(), [], []
            spent = cost = escalated = 0.0
            queue_acc = None
            for round_ in range(ROUNDS + 1):
                asked |= set(todo)
                got = [(i, A.adjudicate(ballots[i])) for i in todo]
                usable = [(i, lab) for i, (lab, _) in got if lab is not None]
                escalated += len(got) - len(usable)
                if round_ and usable:
                    queue_acc = float(np.mean([(model.proba(x[i])[0] > 0.5) == lab for i, lab in usable]))
                xs += [x[i] for i, _ in usable]
                ys += [lab for _, lab in usable]
                spent += float(mins[todo].sum())
                cost += money(mins[todo])
                model = Classifier().fit(np.array(xs), ys)
                ok = (model.proba(hx) > 0.5) == hy
                rows.append({"workload": name, "seed": seed, "strategy": strategy, "round": round_, "minutes": spent, "cost": cost,
                             "items": len(asked), "escalated": escalated, "holdout": float(ok.mean()), "rare": float(ok[hs == 1].mean()),
                             "queue_accuracy": queue_acc, "junk_items": int((s[list(asked)] == 2).sum())})
                pool = np.array([i for i in range(1500) if i not in asked])
                p = model.proba(x[pool])
                order = {"random": lambda: rng.permutation(len(pool)), "uncertain": lambda: A.uncertain_order(p),
                         "diverse": lambda: A.diverse_order(p, x[pool], 40)}[strategy]()
                todo = [int(pool[j]) for j in A.fill_budget(order, mins[pool], ROUND_MIN)[0]]

summary = {}
AT_MIN, AT_COST = 200.0, 120.0
for name in WORKLOADS:
    print(f"\n{name}   (holdout accuracy; +- is a 95% interval on the paired difference from random)")
    print(f"{'strategy':10s} {'@' + str(int(AT_MIN)) + ' min':>8s} {'vs random':>16s} {'@' + str(int(AT_COST)) + ' money':>10s} {'vs random':>16s} {'rare':>6s} {'items':>6s} {'escal.':>7s} {'junk':>5s} {'queue acc':>9s}")
    ref = {}
    for strategy in STRATEGIES:
        runs = [[r for r in rows if (r["workload"], r["strategy"], r["seed"]) == (name, strategy, k)] for k in range(SEEDS)]
        v = {k: np.array([A.utility_at_cost([(r[k], r["holdout"]) for r in run], lim) for run in runs])
             for k, lim in (("minutes", AT_MIN), ("cost", AT_COST))}
        ref = ref or v
        last = {k: float(np.mean([run[-1][k] for run in runs])) for k in ("rare", "items", "escalated", "junk_items", "queue_accuracy", "holdout")}
        d = {k: (float((v[k] - ref[k]).mean()), float(2.09 * (v[k] - ref[k]).std(ddof=1) / SEEDS ** 0.5)) for k in v}
        summary[f"{name}/{strategy}"] = {"at_minutes": round(float(v["minutes"].mean()), 4), "at_money": round(float(v["cost"].mean()), 4),
                                         "diff_minutes": [round(q, 4) for q in d["minutes"]], "diff_money": [round(q, 4) for q in d["cost"]],
                                         "final": {k: round(q, 4) for k, q in last.items()}}
        print(f"{strategy:10s} {v['minutes'].mean():8.3f} {d['minutes'][0]:+8.3f} +-{d['minutes'][1]:.3f} {v['cost'].mean():10.3f} {d['cost'][0]:+8.3f} +-{d['cost'][1]:.3f}"
              f" {last['rare']:6.2f} {last['items']:6.0f} {last['escalated']:7.1f} {last['junk_items']:5.0f} {last['queue_accuracy']:9.2f}")
print("\nrare, items, escal., junk and queue acc are at the final round. queue acc = accuracy on the batch the policy just selected.")

path = labkit.write_run(LAB, "acquisition", rows, {
    "question": "At equal annotation minutes and at equal money, does any query policy beat random on a representative holdout?",
    "workload": {"configuration": f"{SEEDS} seeds; pool 1500; {ROUNDS} rounds of {ROUND_MIN:.0f} minutes; {INIT} starting labels"},
    "aggregated_metrics": summary,
    "confidence": {"method": "t interval on paired seed differences from random (2.09 = t for 20 seeds)", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["2-D toy world; label time is a planted function of ambiguity", "comparison points for minutes and money are fixed in the script"],
})
print(f"wrote {path}")
