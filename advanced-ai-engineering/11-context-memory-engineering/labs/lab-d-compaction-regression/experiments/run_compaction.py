"""Lab D, part 1: what each compaction policy loses, by semantic slice and token ratio.

SIMULATION: see the assumptions at the top of fixtures/world.py.
    python experiments/run_compaction.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from compaction import check_against_raw, linked_summary, retrieval, structured, window  # noqa: E402
from world import SLICES, Item, answer, drop_words, make_world, raw, tokens, values  # noqa: E402

N, RATIOS = 100, (0.5, 0.25, 0.1)


def trim(items, budget):
    while tokens(items) > budget:
        items = items[1:]
    return items


METHODS = {
    "window": lambda ev, b, q: window(ev, b),
    "structured": lambda ev, b, q: structured(ev, b),
    "retrieval": lambda ev, b, q: retrieval(ev, b, q),
    "summary_d1": lambda ev, b, q: linked_summary(ev, b, 1),
    "summary_d3": lambda ev, b, q: linked_summary(ev, b, 3),
    "drop_words": lambda ev, b, q: trim([Item(drop_words(i.text), i.sources) for i in raw(ev)], b),
}
rows = []
for seed in range(N):
    events, probes = make_world(seed)
    full = raw(events)
    T = tokens(full)
    by_seq = {e.seq: e for e in events}
    forgotten = next(p for p in probes if p.slice == "forgotten")
    old_value = {v for e in events if e.kind == "statement" and forgotten.key in e.text for v in values(e.text)}
    for ratio in (1.0, *RATIOS):
        for name, fn in ({"full": None} if ratio == 1.0 else METHODS).items():
            for p in probes:
                items = full if name == "full" else fn(events, int(ratio * T), p.query)
                flags = check_against_raw(items, events)
                bad = {i for i, why in flags if why in ("polarity", "lost_value")}
                fixed = [Item(" ".join(by_seq[s].text for s in it.sources), it.sources) if i in bad else it for i, it in enumerate(items)]
                rows.append({"seed": seed, "method": name, "target_ratio": ratio, "ratio": tokens(items) / T, "slice": p.slice,
                             "correct": answer(items, p, seed) == p.expected,
                             "correct_after_raw_recovery": answer(fixed, p, seed) == p.expected,
                             "ratio_after_recovery": tokens(fixed) / T,
                             "flags": len(flags), "forgotten_value_kept": any(old_value & set(values(i.text)) for i in items)})


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


table = []
print(f"success by slice, n={N} conversations per cell (reader ignores the context in about 8% of probes)")
print(f"{'':20s} ratio " + " ".join(f"{s[:8]:>8s}" for s in SLICES) + "   keeps forgotten value")
for ratio in (1.0, *RATIOS):
    for name in (["full"] if ratio == 1.0 else METHODS):
        sub = [r for r in rows if r["method"] == name and r["target_ratio"] == ratio]
        t = {"method": name, "target_ratio": ratio, "ratio": round(mean(r["ratio"] for r in sub), 3)}
        for key in ("correct", "correct_after_raw_recovery"):
            t[key] = {s: round(mean(r[key] for r in sub if r["slice"] == s), 2) for s in SLICES}
        t["ratio_after_recovery"] = round(mean(r["ratio_after_recovery"] for r in sub), 3)
        t["forgotten_value_kept"] = round(mean(r["forgotten_value_kept"] for r in sub if r["slice"] == "forgotten"), 2)
        table.append(t)
        print(f"{name:12s} <= {ratio:.2f}  {t['ratio']:.2f} " + " ".join(f"{t['correct'][s]:8.2f}" for s in SLICES) + f"   {t['forgotten_value_kept']:.2f}")
full = table[0]["correct"]
print("\nslices where a method loses more than 0.10 against the full conversation:")
for t in table[1:]:
    t["lost_slices"] = [s for s in SLICES if t["correct"][s] < full[s] - 0.10]
    print(f"  {t['method']:12s} <= {t['target_ratio']:.2f}: {', '.join(t['lost_slices']) or 'none'}")
print("\nafter replacing items flagged 'polarity' or 'lost_value' by their raw sources (<= 0.50):")
for t in table:
    if t["target_ratio"] == 0.5:
        a = t["correct_after_raw_recovery"]
        print(f"  {t['method']:12s} negation {t['correct']['negation']:.2f} -> {a['negation']:.2f}   exception {t['correct']['exception']:.2f} -> {a['exception']:.2f}"
              f"   ratio {t['ratio']:.2f} -> {t['ratio_after_recovery']:.2f}")
# Raw data: one line per conversation and method. Position i of each list or string is SLICES[i].
packed = {}
for r in rows:
    c = packed.setdefault((r["seed"], r["method"], r["target_ratio"]), {
        "seed": r["seed"], "method": r["method"], "target_ratio": r["target_ratio"], "correct": "", "correct_after_raw_recovery": "", "ratio": [], "flags": []})
    c["correct"] += str(int(r["correct"]))
    c["correct_after_raw_recovery"] += str(int(r["correct_after_raw_recovery"]))
    c["ratio"].append(round(r["ratio"], 3))
    c["flags"].append(r["flags"])
print("wrote", labkit.write_run(LAB, "compaction", list(packed.values()), {
    "question": "Does any compaction policy keep every semantic slice?",
    "workload": {"configuration": {"conversations": N, "ratios": list(RATIOS)}},
    "aggregated_metrics": {"table": table},
    "known_limitations": ["synthetic conversations, compressors and reader", "what a summary loses follows from the toy summarizer's rule"]}))
