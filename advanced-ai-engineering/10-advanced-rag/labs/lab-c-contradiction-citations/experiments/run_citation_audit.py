"""Lab C experiment 2: the same answers scored with adjudicated labels and with two evaluators.

    python experiments/run_citation_audit.py
"""
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from answers import NoisyJudge, Oracle, OverlapJudge, make_answers  # noqa: E402
from citations import aggregate, agreement, score_answer  # noqa: E402

N, SEED, BOOT = 300, 22, 500
answers, passages = make_answers(N, SEED)
oracle = Oracle(passages)
JUDGES = {"adjudicated": oracle, "word overlap": OverlapJudge(passages), "noisy judge": NoisyJudge(passages)}

# Items for calibration: every support-required claim that carries a citation.
items = [c for claims in answers for c in claims if c.support_required and c.citations]
human = [oracle(list(c.citations), c) for c in items]

rows, summary = [], {}
for name, judge in JUDGES.items():
    counts = [score_answer(claims, judge) for claims in answers]
    rows += [{"judge": name, "answer": i, **vars(c)} for i, c in enumerate(counts)]
    agg = aggregate(counts)
    rng, boot = random.Random(1), []
    for _ in range(BOOT):                       # resample whole answers: claims within one are not independent
        boot.append(aggregate(rng.choices(counts, k=N))["completeness"]["micro"])
    boot.sort()
    summary[name] = {"metrics": agg, "completeness_micro_95ci": [round(boot[12], 3), round(boot[487], 3)],
                     "agreement": agreement([judge(list(c.citations), c) for c in items], human)}
    print(name)
    for k, v in agg.items():
        print(f"   {k:12} micro {v['micro']:.3f}  macro {v['macro']:.3f}  excluded {v['excluded']}")
    print("   completeness micro 95% interval", summary[name]["completeness_micro_95ci"])
    print("   agreement", {k: round(v, 3) for k, v in summary[name]["agreement"].items()})

path = labkit.write_run(LAB, "citation-audit", rows, {
    "question": "How far do marker counting and imperfect evaluators move citation metrics?",
    "workload": {"answers": N, "seed": SEED, "calibration_items": len(items)},
    "aggregated_metrics": summary,
    "confidence": {"method": "bootstrap over answers", "confidence_level": 0.95,
                   "intervals": {k: v["completeness_micro_95ci"] for k, v in summary.items()}},
    "known_limitations": ["the defect mix and the noisy judge's error rates are inputs",
                          "the oracle is exact only in this toy world"],
})
print(f"wrote {len(rows)} rows to {path}")
