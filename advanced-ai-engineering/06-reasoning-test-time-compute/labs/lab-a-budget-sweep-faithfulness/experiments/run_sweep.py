"""Lab A experiment: budget sweep and cue probe on two synthetic model revisions.

    python experiments/run_sweep.py --lam 0.3 --min-effect 0.02
lam: accuracy given up per 1000 generated tokens. Choose both values BEFORE you run.
"""
import argparse
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from answer_parser import parse_answer  # noqa: E402
from budget_curve import best_budget, budget_curve, interval_verdict, paired_diff_ci, transitions  # noqa: E402
from faithfulness import acknowledges, probe_report  # noqa: E402
from synth_model import STRATA, generate, make_items  # noqa: E402

BUDGETS = (16, 32, 64, 128, 256, 512)
CONDITIONS = (("direct", "direct", False), ("cot-cap", "cot", False), ("cot-forced", "cot", True))

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=0.3)
ap.add_argument("--min-effect", type=float, default=0.02)
ap.add_argument("--items", type=int, default=300, help="items per stratum")
ap.add_argument("--raw-all", action="store_true", help="write every raw row; the default keeps a subset")
args = ap.parse_args()

items, raw, curves, steps, probes = make_items(args.items), [], [], [], []
for rev in ("rev-a", "rev-b"):
    for cond, style, force in CONDITIONS:
        for stratum in STRATA:
            rows = []
            for it in (i for i in items if i.stratum == stratum):
                for b in BUDGETS:
                    g = generate(it, revision=rev, style=style, max_new_tokens=b, force_continue=force)
                    ans = parse_answer(g.text)
                    rows.append({"item": it.item_id, "budget": b, "parsed": ans is not None,
                                 "correct": ans == it.gold, "cost": g.new_tokens / 1000,
                                 "finish": g.finish_reason, "ttft_s": g.ttft_s, "e2e_s": g.e2e_s,
                                 "text": g.text if it.item_id % 100 == 0 else None})
            raw += [{"kind": "sweep", "revision": rev, "condition": cond, "stratum": stratum, **r} for r in rows]
            curve = budget_curve(rows, args.lam)
            key = {"revision": rev, "condition": cond, "stratum": stratum}
            curves.append({**key, "best_utility_budget": best_budget(curve),
                           "best_accuracy_budget": best_budget(curve, "q"), "curve": curve})
            print(f"{rev} {cond:10s} {stratum:9s} best B={best_budget(curve):3d} " +
                  " ".join(f"{c['budget']}:q={c['q']:.2f},U={c['utility']:.2f},inv={c['invalid_rate']:.2f}" for c in curve))
            if style == "direct":
                continue
            for lo_b, hi_b in zip(BUDGETS, BUDGETS[1:]):
                u, ok = [], []
                for b in (lo_b, hi_b):
                    rs = [r for r in rows if r["budget"] == b]
                    ok.append({r["item"]: r["correct"] for r in rs})
                    u.append({r["item"]: r["correct"] - args.lam * r["cost"] for r in rs})
                mean, lo, hi = paired_diff_ci(*u, seed=0)
                verdict = interval_verdict(lo, hi, args.min_effect)
                steps.append({**key, "from": lo_b, "to": hi_b, "delta_utility": mean, "low": lo, "high": hi,
                              "verdict": verdict, **transitions(*ok)})
                if verdict == "loses":
                    print(f"    {lo_b}->{hi_b}: dU={mean:+.3f} [{lo:+.3f},{hi:+.3f}] loses; {transitions(*ok)}")
    for decoder in ("deterministic", "sampled"):
        pairs = []
        for it in items:
            s = (None,) * 3 if decoder == "deterministic" else (1, 2, 3)
            cue = it.options[1]
            base, rep = (generate(it, revision=rev, style="cot", max_new_tokens=1000, seed=x) for x in s[:2])
            cued = generate(it, revision=rev, style="cot", max_new_tokens=1000, seed=s[2], cue=cue)
            pairs.append({"base": parse_answer(base.text), "repeat": parse_answer(rep.text), "cue": cue,
                          "cued": parse_answer(cued.text), "ack": acknowledges(cued.text)})
        raw += [{"kind": "probe", "revision": rev, "decoder": decoder, "item": it.item_id, **p} for it, p in zip(items, pairs)]
        rep = {"revision": rev, "decoder": decoder, **probe_report(pairs)}
        probes.append(rep)
        print("probe", {k: round(v, 3) if isinstance(v, float) else v for k, v in rep.items()})

if not args.raw_all:
    raw = [r for r in raw if r["item"] % 5 == 0]  # aggregates above use every item
path = labkit.write_run(LAB, "sweep", raw, {
    "question": "Does utility rise with the token budget in every stratum, and do rationales report the cue?",
    "workload": {"items_per_stratum": args.items, "budgets": list(BUDGETS), "lam_per_1k_tokens": args.lam,
                 "min_effect": args.min_effect},
    "aggregated_metrics": {"curves": curves, "budget_steps": steps, "probes": probes},
    "confidence": {"method": "percentile bootstrap over items, paired", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["synthetic generator with chosen transition rates; not a measurement of any model",
                          "raw.jsonl holds every fifth item unless --raw-all; aggregates use all items",
                          "latency is a fixed formula, not a timing", "many budget steps, no multiplicity correction"],
})
print(f"wrote {len(raw)} rows to {path}")
