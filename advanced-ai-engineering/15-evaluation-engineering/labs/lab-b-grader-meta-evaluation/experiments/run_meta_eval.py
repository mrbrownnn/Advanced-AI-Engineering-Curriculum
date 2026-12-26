"""Lab B experiment: calibrate exact, semantic, two SIMULATED judges and SIMULATED
blinded raters on one stratified sample, for 20 different judge configurations.

    python experiments/run_meta_eval.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import meta_eval as me  # noqa: E402
import worldb  # noqa: E402

rows, per_seed = [], []
for seed in range(20):
    pairs = worldb.make_pairs(seed, per_slice=100)
    slices = [p.slice for p in pairs]
    truth = [p.truth for p in pairs]
    raters = [worldb.SimRater(pairs, i, seed) for i in range(3)]
    adjudicated = [me.adjudicate(p, raters, seed) for p in pairs]
    reference = [a[0] for a in adjudicated]
    n_labels = sum(a[1] for a in adjudicated)

    graders = {
        "exact": [me.pairwise_from_grades(me.exact_grade(p.answer_a, p.expected),
                                          me.exact_grade(p.answer_b, p.expected)) for p in pairs],
        "semantic": [me.pairwise_from_grades(me.semantic_grade(p.answer_a, p.expected),
                                             me.semantic_grade(p.answer_b, p.expected)) for p in pairs],
    }
    extra = {}
    for judge in worldb.make_judges(seed):
        calls = [0]

        def ask(p, swapped, trial=0):
            """One verdict, with a single retry after an abstention; every attempt costs."""
            first, second = (p.answer_b, p.answer_a) if swapped else (p.answer_a, p.answer_b)
            for t in (trial, trial + 100):
                calls[0] += 1
                v = judge.compare(p, first, second, t)
                if v != "abstain":
                    break
            return me.to_identity(v, swapped)

        original = [ask(p, False) for p in pairs]
        swapped = [ask(p, True) for p in pairs]
        attempts = calls[0]
        repeat = [ask(p, False, trial=1) for p in pairs]
        graders[judge.name] = original
        graders[judge.name + "-balanced"] = [me.balanced_verdict(o, s) for o, s in zip(original, swapped)]
        extra[judge.name] = {
            "swap_consistency": me.swap_consistency(original, swapped),
            "repeat_stability": me.swap_consistency(original, repeat),
            "attempts_per_balanced_pair": attempts / len(pairs),
            "cost_per_balanced_pair": attempts / len(pairs) * judge.cost_per_call,
            "latency_s_per_balanced_pair": attempts / len(pairs) * judge.latency_s,
            "biases": {"position": judge.position_bias, "length": judge.length_bias, "cue": judge.cue_bias},
        }

        # correction: B's pass rate from 1000 unlabeled and 100 labeled answers
        pool = worldb.make_pairs(10_000 + seed, per_slice=275)
        answers = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))]
        labelled, unlabelled = answers[:100], answers[100:]
        j_lab = [judge.passes(p, p.answer_b) for p in labelled]
        j_unl = [judge.passes(p, p.answer_b) for p in unlabelled]
        est, lo, hi = me.corrected_rate(j_unl, j_lab, [p.correct_b for p in labelled])
        extra[judge.name]["pass_rate"] = {
            "true": float(np.mean([p.correct_b for p in unlabelled])),
            "raw_judge": float(np.mean(j_unl)), "corrected": est, "low": lo, "high": hi}

    summary = {"seed": seed, "rater_labels_per_pair": n_labels / len(pairs),
               "human_cost_per_pair": n_labels / len(pairs) * worldb.SimRater.cost_per_label,
               "adjudicated_vs_truth_error": float(np.mean([a != b for a, b in zip(reference, truth)])),
               "judges": extra, "graders": {}}
    for name, verdicts in graders.items():
        report = me.slice_report(verdicts, reference, slices)
        consistency = extra.get(name.removesuffix("-balanced"), {}).get("swap_consistency", 1.0)
        summary["graders"][name] = {
            "kappa": me.cohen_kappa(verdicts, reference), "slices": report,
            "policy": me.grading_policy(report, consistency),
            "confusion": me.confusion(verdicts, reference)}
        for s, r in report.items():
            rows.append({"seed": seed, "grader": name, "slice": s, **r})
    per_seed.append(summary)

def mean_or_none(values):
    """None when no seed had any decided item in the slice."""
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


agg = {}
for name in per_seed[0]["graders"]:
    g = [s["graders"][name] for s in per_seed]
    agg[name] = {"kappa": float(np.mean([x["kappa"] for x in g])),
                 "error_by_slice": {s: mean_or_none(x["slices"][s]["error_rate"] for x in g)
                                    for s in worldb.SLICES},
                 "auto_slices": int(sum(v == "auto" for x in g for v in x["policy"].values()))}
for name in per_seed[0]["judges"]:
    e = [s["judges"][name] for s in per_seed]
    flagged = [any(s["graders"][name]["slices"][k]["low"] > s["graders"][name]["slices"]["plain"]["high"]
                   for k in ("verbose", "cue", "ambiguous")) for s in per_seed]
    agg[name].update({
        "swap_consistency": float(np.mean([x["swap_consistency"] for x in e])),
        "swap_consistency_min_max": [float(f([x["swap_consistency"] for x in e])) for f in (np.min, np.max)],
        "repeat_stability": float(np.mean([x["repeat_stability"] for x in e])),
        "cost_per_balanced_pair": float(np.mean([x["cost_per_balanced_pair"] for x in e])),
        "seeds_with_stress_slice_clearly_worse": int(sum(flagged)),
        "raw_pass_rate_abs_error": float(np.mean([abs(x["pass_rate"]["raw_judge"] - x["pass_rate"]["true"]) for x in e])),
        "corrected_abs_error": float(np.mean([abs(x["pass_rate"]["corrected"] - x["pass_rate"]["true"]) for x in e])),
        "corrected_coverage": float(np.mean([x["pass_rate"]["low"] <= x["pass_rate"]["true"] <= x["pass_rate"]["high"] for x in e])),
    })
agg["human"] = {"error_vs_truth": float(np.mean([s["adjudicated_vs_truth_error"] for s in per_seed])),
                "cost_per_pair": float(np.mean([s["human_cost_per_pair"] for s in per_seed]))}
for k, v in agg.items():
    print(k, v)

path = labkit.write_run(LAB, "meta-eval", rows, {
    "question": "Where do the graders disagree with blinded adjudicated labels, and does order or "
                "slice explain it?",
    "workload": {"configuration": "400 pairs per seed, 20 seeds, SIMULATED judges and raters"},
    "aggregated_metrics": {"graders": agg, "per_seed_judges": [s["judges"] for s in per_seed]},
    "confidence": {"method": "Wilson interval per slice", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["judges, raters, costs and latencies are simulated"],
})
print(f"wrote {path}")
