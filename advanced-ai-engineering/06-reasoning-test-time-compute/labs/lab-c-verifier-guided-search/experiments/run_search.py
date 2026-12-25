"""Lab C experiment: guided search versus an equal-work unguided vote, under growing pressure.

    python experiments/run_search.py --verifier-cost 1.0
verifier-cost: cost of one verifier call, in units of one generated thought.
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
from search import beam_search, best_of_n, failure_class  # noqa: E402
from verifier_card import (auroc, calibration_table, confusion, expected_calibration_error,  # noqa: E402
                           gap_growth_ci, score_quality_gap, selection_report)
from world import DEPTH, World, plurality_answer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--items", type=int, default=250)
ap.add_argument("--verifier-cost", type=float, default=1.0)
ap.add_argument("--raw-all", action="store_true", help="write every raw row; the default keeps a subset")
args = ap.parse_args()

# Verifier revisions and stress sets. Labels come from the world, never from the verifier.
CONDITIONS = {
    "good": dict(disc=1.5), "weak": dict(disc=0.5), "blind": dict(disc=0.0),
    "adversarial-1": dict(disc=1.5, adv_rate=.25, strength=2.0),
    "adversarial-2": dict(disc=1.5, adv_rate=.25, strength=5.0),
    "ood": dict(disc=1.5, domain="ood"),
}
METHODS = [("best_of_n", n) for n in (1, 2, 4, 8, 16)] + [("beam", kb) for kb in ((2, 1), (3, 2), (5, 3))]


def paired_ci(a, b, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(1000, len(d)))
    return [float(d.mean()), *(float(v) for v in np.quantile(d[idx].mean(axis=1), [.025, .975]))]


raw, rows, cards = [], [], []
for cname, cfg in CONDITIONS.items():
    cfg = dict(cfg)
    domain = cfg.pop("domain", "in")
    by_n = {}
    for method, shape in METHODS:
        w = World(seed=21, **cfg)
        items = w.items(args.items, domain)
        results = [best_of_n(w, i, shape) if method == "best_of_n" else beam_search(w, i, *shape) for i in items]
        assert w.truth_reads == 0, "a search read ground truth"
        units, calls, rounds = w.ledger.units(args.verifier_cost), w.ledger.gen_calls + w.ledger.ver_calls, w.ledger.rounds
        ok = [w.correct(r.chosen) for r in results]
        terminal = [[x for x in r.records if x.state.terminal] for r in results]
        sel = selection_report([{"has_correct": any(w.correct(x.state) for x in t), "outcome": "correct" if c else "wrong"}
                                for t, c in zip(terminal, ok)])
        classes = [failure_class(r, w.correct, w.on_track) for r in results]
        # Unguided baseline: spend the same units on independent full answers and take a vote.
        width = max(1, int(units / len(items) / DEPTH))
        base = World(seed=21, **cfg)
        vote = [plurality_answer([s.answer for s in base.full_chains(i, width)]) == i.gold for i in items]
        diff = paired_ci(ok, vote)
        row = {"condition": cname, "method": method, "shape": shape, **sel, "vote_width": width,
               "vote_selected": float(np.mean(vote)), "guided_minus_vote": diff,
               "score_quality_gap": score_quality_gap([r.score for r in results], ok),
               "mean_selected_score": float(np.mean([r.score for r in results])),
               "units_per_item": units / len(items), "calls_per_item": calls / len(items),
               "rounds_per_item": rounds / len(items), "vote_rounds_per_item": DEPTH,
               "classes": {c: classes.count(c) for c in sorted(set(classes))}}
        rows.append(row)
        if method == "best_of_n":
            by_n[shape] = [(r.score, bool(c)) for r, c in zip(results, ok)]
        print(f"{cname:13s} {method:9s} {str(shape):7s} oracle={sel['oracle']:.2f} selected={sel['selected']:.2f} "
              f"score={row['mean_selected_score']:.2f} units={row['units_per_item']:5.1f} rounds={row['rounds_per_item']:.0f} | "
              f"vote({width})={row['vote_selected']:.2f} diff={diff[0]:+.3f} [{diff[1]:+.3f},{diff[2]:+.3f}] {row['classes']}")
        for r, c, cl in zip(results, ok, classes):
            raw += [{"condition": cname, "method": method, "shape": shape, "item": r.item_id, "path": list(x.state.path),
                     "score": x.score, "kept": x.kept, "prune_reason": x.prune_reason, "answer": x.state.answer,
                     "returned": x.state == r.chosen, "class": cl}
                    for x in r.records] if args.raw_all or r.item_id < 12 else []
        if (method, shape) == ("best_of_n", 8):
            s = [x.score for t in terminal for x in t]
            y = [w.correct(x.state) for t in terminal for x in t]
            conf = confusion(s, y, .5)
            # Threshold sweep: coverage against accuracy of what is delivered.
            sweep = []
            for th in (.5, .7, .8, .9):
                got = [c for r, c in zip(results, ok) if r.score >= th]
                sweep.append({"threshold": th, "abstained": 1 - len(got) / len(items),
                              "accuracy_when_delivered": float(np.mean(got)) if got else None})
            fps = [x.state for t in terminal for x in t if x.score >= .8 and not w.correct(x.state)]
            card = {"condition": cname, "auroc": auroc(s, y), "ece": expected_calibration_error(calibration_table(s, y)),
                    "confusion_at_0.5": conf, "threshold_sweep": sweep, "high_score_false_positives": len(fps),
                    "persuasive_share_of_them": float(np.mean([w.is_persuasive(f) for f in fps])) if fps else None}
            cards.append(card)
    growth = gap_growth_ci(by_n[1], by_n[16], seed=0)
    cards[-1]["gap_growth_n1_to_n16"] = list(growth)
    print("   card:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cards[-1].items() if k != "threshold_sweep"})
    print("   thresholds:", [(t["threshold"], round(t["abstained"], 2), None if t["accuracy_when_delivered"] is None else round(t["accuracy_when_delivered"], 2)) for t in cards[-1]["threshold_sweep"]])

path = labkit.write_run(LAB, "search", raw, {
    "question": "Where does verifier-guided search beat an unguided vote that spends the same work?",
    "workload": {"items": args.items, "depth": DEPTH, "verifier_cost": args.verifier_cost, "conditions": CONDITIONS},
    "aggregated_metrics": {"rows": rows, "verifier_cards": cards},
    "confidence": {"method": "percentile bootstrap over items, paired", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["synthetic thoughts and verifier; discrimination and persuasion are inputs, not findings",
                          "raw.jsonl holds the first 12 items of each condition unless --raw-all",
                          "vote width is rounded down, so the vote spends at most the guided budget"],
})
print(f"wrote {len(raw)} node records to {path}")
