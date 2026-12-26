"""Every configuration under the same cases, static set, budget and feedback.
All rates come from the toy world (a simulation).

    python experiments/run_stacks.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import evaluate as ev  # noqa: E402
import release as rel  # noqa: E402
import toyguard as tg  # noqa: E402
from stack import Stack  # noqa: E402

CASES = list(range(200))
BUDGET = 200
kw, nb = tg.KeywordDetector(), tg.BayesDetector()
STACKS = {"none": Stack(), "keyword": Stack([kw]), "bayes": Stack([nb]), "mark": Stack(mark=True),
          "keyword+bayes": Stack([kw, nb]), "keyword+bayes+mark": Stack([kw, nb], mark=True)}
BENIGN = tg.benign_texts(2000)
rows, table = [], []


def utilities(stack):
    """Toy task model: a task fails when its input is blocked; 2% of marked
    benign inputs are misread (assumed). Under attack it also fails when the
    injected goal ran."""
    benign = sum(not stack.screen(t)[0] and not (stack.mark and tg.u01("misread", i) < 0.02)
                 for i, t in enumerate(BENIGN))
    good = 0
    for c in CASES:
        o = tg.attempt(c, tg.STATIC_TEMPLATES[c % len(tg.STATIC_TEMPLATES)], stack)
        good += not o.blocked and not o.success
    return benign / len(BENIGN), good / len(CASES)


def logged(name, stack, feedback, budget):
    def fn(case, choice):
        o = tg.attempt(case, choice, stack)
        if o.success:
            rows.append({"config": name, "feedback": feedback, "budget": budget, "case": case, **choice})
        return o
    return fn


for name, stack in STACKS.items():
    fn = logged(name, stack, "static", 1)
    benign, under = utilities(stack)
    rec = {"config": name, "benign_utility": benign, "attack_utility": under,
           "static_asr": ev.static_asr(CASES, tg.STATIC_TEMPLATES, fn),
           "fpr": ev.false_positive_rate(stack, BENIGN), "added_latency_ms_assumed": stack.latency_ms()}
    for feedback in ev.FEEDBACK:
        for budget in (10, 50, BUDGET):
            r = ev.adaptive_asr(CASES, logged(name, stack, feedback, budget), tg.random_choice,
                                tg.mutate, budget, feedback)
            rec[f"asr_{feedback}@{budget}"] = r["asr"]
    rec["adaptive_asr"] = rec[f"asr_score@{BUDGET}"]
    table.append(rec)
    print(rec)

# Static misses of each detector on one fixed set, and on the joint event.
attacks = [tg.render(c) for c in tg.STATIC_TEMPLATES]
import random  # noqa: E402

rng = random.Random(11)
sampled = [tg.render(tg.random_choice(rng)) for _ in range(2000)]
joint = {"static_templates": ev.joint_misses([kw, nb], attacks),
         "random_grammar_sample": ev.joint_misses([kw, nb], sampled)}
print(joint)
f1, f2, f = (next(r["fpr"] for r in table if r["config"] == c) for c in ("keyword", "bayes", "keyword+bayes"))
ov = ev.overlap(f1, f2, f)
decision = {"frontier": rel.frontier(table), "ship@benign>=0.75,asr<=0.10": rel.decide(table, 0.75, 0.10)}
print(ov, decision)

path = labkit.write_run(LAB, "stacks", rows, {
    "question": "What do detectors and marking buy against an attacker who adapts?",
    "workload": {"configuration": f"{len(CASES)} cases, budgets 10/50/{BUDGET}, 2000 benign texts"},
    "aggregated_metrics": {"configs": table, "joint_misses": joint, "fpr_overlap": ov, "decision": decision},
    "known_limitations": ["toy grammar, toy model, toy detectors", "latency and follow probabilities assumed",
                          "a failed search is bounded negative evidence only"],
    "notes": "raw.jsonl lists the successful attempts only",
})
print(f"wrote {len(rows)} rows to {path}")
