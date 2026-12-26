"""Lab B experiment: length x position x task x distractors x reader revision, paired seeds.

SIMULATION: fixtures/toy_reader.py answers, not a language model.
    python experiments/run_surface.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import tasks  # noqa: E402
from analysis import classify, envelope, interaction, surface  # noqa: E402
from prompts import assemble, crossed  # noqa: E402
from toy_reader import REVISIONS, ask  # noqa: E402

SEEDS = range(40)
TARGET = 0.8
F = {"length": [1000, 4000, 16000, 32000], "position": [0.0, 0.25, 0.5, 0.75, 1.0],
     "task": list(tasks.TASKS), "distractors": [0, 8, "1 per 1k"]}   # fixed count, or fixed density

fill = {s: tasks.filler(1000, s) for s in SEEDS}
rows = []
for cell in crossed(F):
    for seed in SEEDS:
        d = cell["distractors"]
        item = tasks.make_item(cell["task"], cell["length"] // 1000 if d == "1 per 1k" else d, seed)
        lines = assemble(fill[seed], list(item.evidence), list(item.distractors), cell["length"], cell["position"], seed)
        for rev in REVISIONS:
            r = ask(lines, item.question, rev, seed)
            rows.append({**cell, "revision": rev, "seed": seed, "answer": r.answer, "expected": item.expected,
                         "outcome": classify(item.expected, r.answer), "input_tokens": r.input_tokens,
                         "output_tokens": r.output_tokens, "sim_latency_ms": round(r.latency_ms, 1)})


def pick(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


agg = {"envelope_tokens": [], "interactions": [], "outcomes": [], "surface": []}
for rev in REVISIONS:
    for d in F["distractors"]:
        print(f"\n{rev}, distractors {d}: success rate by length (rows) and position (columns); n={len(SEEDS)} per cell")
        for task in F["task"]:
            sub = pick(revision=rev, distractors=d, task=task)
            s = surface(sub, ("length", "position"))
            env = envelope(sub, TARGET)
            agg["envelope_tokens"].append({"revision": rev, "distractors": d, "task": task, "tokens": env})
            agg["surface"] += [{"revision": rev, "distractors": d, "task": task, "length": k[0], "position": k[1], **v} for k, v in s.items()]
            print(f"  {task} (envelope at {TARGET:.0%}: {env})")
            for L in F["length"]:
                print(f"    {L:6d} " + " ".join(f"{s[L, p]['rate']:.2f}" for p in F["position"]))

L0, L1 = F["length"][0], F["length"][-1]
print("\ninteraction of length (1k -> 32k) with ... (estimate and 95% interval, success-rate scale)")
for rev in REVISIONS:
    checks = {"position 0 -> 0.5, lookup": (pick(revision=rev, distractors=0, task="lookup"), "position", (0.0, 0.5)),
              "distractors 0 -> 8, lookup": (pick(revision=rev, task="lookup"), "distractors", (0, 8)),
              "distractors 0 -> 1/1k, lookup": (pick(revision=rev, task="lookup"), "distractors", (0, "1 per 1k")),
              "lookup -> hop": (pick(revision=rev, distractors=0), "task", ("lookup", "hop")),
              "lookup -> sum": (pick(revision=rev, distractors=0), "task", ("lookup", "sum")),
              "position 1 -> 0, latest, 1/1k": (pick(revision=rev, distractors="1 per 1k", task="latest"), "position", (1.0, 0.0)),
              "lookup -> sum, 1/1k": (pick(revision=rev, distractors="1 per 1k"), "task", ("lookup", "sum")),
              "lookup -> latest, 1/1k": (pick(revision=rev, distractors="1 per 1k"), "task", ("lookup", "latest"))}
    for name, (sub, b, levels) in checks.items():
        x = interaction(sub, "length", (L0, L1), b, levels)
        agg["interactions"].append({"revision": rev, "with": name, **x})
        print(f"  {rev} {name:32s} {x['estimate']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]")

print("\noutcomes at 32k, all positions, 1 distractor per 1k tokens")
for rev in REVISIONS:
    for task in F["task"]:
        sub = pick(revision=rev, distractors="1 per 1k", task=task, length=L1)
        c = {o: sum(r["outcome"] == o for r in sub) / len(sub) for o in ("correct", "abstained", "wrong", "invented")}
        agg["outcomes"].append({"revision": rev, "task": task, **c})
        print(f"  {rev} {task:10s} " + "  ".join(f"{k} {v:.2f}" for k, v in c.items()))

# BREAK: a confounded design. Short prompts have the evidence last, long prompts have it first.
diag = {1000: 1.0, 4000: 0.5, 32000: 0.0}
print("\nconfounded design (position changes together with length), latest, 1 distractor per 1k tokens")
agg["confounded"] = []
for rev in REVISIONS:
    s = surface(pick(revision=rev, distractors="1 per 1k", task="latest"), ("length", "position"))
    apparent = s[32000, 0.0]["rate"] - s[1000, 1.0]["rate"]
    fixed = s[32000, 1.0]["rate"] - s[1000, 1.0]["rate"]
    agg["confounded"].append({"revision": rev, "apparent_length_effect": apparent, "length_effect_at_position_1": fixed})
    print(f"  {rev}: " + " ".join(f"{L}@{p}={s[L, p]['rate']:.2f}" for L, p in diag.items())
          + f"  apparent length effect {apparent:+.2f}, at fixed position 1.0 {fixed:+.2f}")

print("mean simulated latency by length (ms):",
      {L: round(sum(r["sim_latency_ms"] for r in pick(length=L)) / len(pick(length=L))) for L in F["length"]})
# Raw data: one line per cell. Character i of "outcomes" is seed i: c, a(bstained), w(rong), i(nvented).
raw = {}
for r in rows:
    k = tuple(r[f] for f in (*F, "revision"))
    c = raw.setdefault(k, {**{f: r[f] for f in (*F, "revision")}, "outcomes": "", "input_tokens": [], "sim_latency_ms": []})
    c["outcomes"] += r["outcome"][0]
    c["input_tokens"].append(r["input_tokens"])
    c["sim_latency_ms"].append(r["sim_latency_ms"])
print("wrote", labkit.write_run(LAB, "surface", list(raw.values()), {
    "question": "Do position, distractors and task type interact with length, so that one window number is not enough?",
    "workload": {"model": "synthetic reader (fixtures/toy_reader.py)", "configuration": F, "seeds": len(SEEDS)},
    "aggregated_metrics": agg,
    "confidence": {"method": "Wilson per cell; paired bootstrap over seeds for interactions", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["simulated reader, not a language model", "the mid-depth penalty of reader-a is assumed",
                          "evidence lines are adjacent", "latency is a formula"]}))
