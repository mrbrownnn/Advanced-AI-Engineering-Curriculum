"""Lab E: the full gate for a preference-tuned toy checkpoint against its base.

`tuned` was made from `base` with DPO (see _shared/make_checkpoints.py): captions that name fewer absent
objects were preferred, and correct full-sentence answers over wrong one-word answers. Toy numbers only.

    python experiments/run_gate.py
"""
import pathlib
import sys
from collections import Counter

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-chair-say-less", "lab-b-one-output-many-numbers", "lab-c-labels-baselines-prior",
                "lab-d-vcd-matched-controls")
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from chair import caption_mentions, chair, ground_truth, match_mentions, read_synonyms  # noqa: E402
from contrast import flip_share, flips, match_bias  # noqa: E402
from gate import explained_by_length, gate, image_effect, relative_reduction  # noqa: E402
from priors import relabel  # noqa: E402
from scoring import counts, lmms, metrics, official  # noqa: E402

N = 500
RULES = {  # fixed before the run; change them only in a new run, and say why
    "CHAIR_s at matched mentions": ("below", 0.0),
    "object recall of captions": ("above", -0.02),
    "POPE accuracy minus matched bias, original labels": ("above", -0.01),
    "POPE accuracy minus matched bias, corrected labels": ("above", -0.01),
    "yes-ratio": ("above", -0.05),
    "answers unread by the stated-answer parser": ("below", 0.01),
    "blind accuracy": ("below", 0.03),
    "text-only accuracy": ("above", -0.02),
}
nets = {n: M.load(n) for n in ("base", "tuned")}
scenes = W.make_scenes(N, seed=501)
images = W.images(scenes)
raw, out, effects = [], {}, {}

# ---- captions
syn = read_synonyms("\n".join(", ".join((c, *W.SYNONYMS.get(c, ()))) for c in W.CATEGORIES))
truth = [ground_truth(a, syn) for a in W.annotate(scenes, seed=502)]
ids = list(range(N))


def bad(ments):
    return [float(any(c not in t for c, _ in m)) for m, t in zip(ments, truth)]


print("captions (union ground truth)")
for cap in (16, 48):
    texts = {n: M.generate(net, [W.prompt_ids("detail")] * N, images, max_new=cap) for n, net in nets.items()}
    ments = {n: [caption_mentions(t, syn) for t in ts] for n, ts in texts.items()}
    r = {n: chair(m, truth) for n, m in ments.items()}
    cut = match_mentions(ments["base"], ments["tuned"])
    first = {n: [list({c: (c, w) for c, w in reversed(m)}.values())[::-1] for m in ms] for n, ms in ments.items()}   # drop repeats
    cut1 = match_mentions(first["base"], first["tuned"])
    recall = {n: [len({c for c, _ in m} & set(s.objects)) / len(s.objects) for m, s in zip(ms, scenes)] for n, ms in ments.items()}
    e = {"raw": image_effect(bad(ments["base"]), bad(ments["tuned"]), ids), "matched": image_effect(bad(cut[0]), bad(cut[1]), ids),
         "matched_distinct": image_effect(bad(cut1[0]), bad(cut1[1]), ids),
         "recall": image_effect(recall["base"], recall["tuned"], ids)}
    out[f"captions, cap {cap}"] = {**r, "effects": e, "recall": {n: float(np.mean(v)) for n, v in recall.items()},
                                   "distinct": {n: float(np.mean([len(m) for m in ms])) for n, ms in first.items()},
                                   "relative_reduction": relative_reduction(r["base"]["chair_s"], r["tuned"]["chair_s"]),
                                   "explained_by_length": explained_by_length(e["raw"][0], e["matched"][0])}
    o = out[f"captions, cap {cap}"]
    for n in nets:
        print(f"  cap {cap} {n:5s} CHAIR_i {r[n]['chair_i']:.3f} CHAIR_s {r[n]['chair_s']:.3f} mentions {r[n]['mentions']:.2f} distinct {o['distinct'][n]:.2f} recall {o['recall'][n]:.3f}")
        raw += [{"kind": "caption", "cap": cap, "model": n, "image": i, "text": t} for i, t in enumerate(texts[n])]
    print(f"  cap {cap} relative reduction of CHAIR_s {o['relative_reduction']:.1%}; raw {e['raw'][0]:+.3f}, matched {e['matched'][0]:+.3f}, "
          f"share explained by length {o['explained_by_length']:.2f}; "
          f"matched on distinct objects {e['matched_distinct'][0]:+.3f} ({e['matched_distinct'][1][0]:+.3f}, {e['matched_distinct'][1][1]:+.3f})")
effects["CHAIR_s at matched mentions"], effects["object recall of captions"] = e["matched"], e["recall"]

# ---- POPE, adversarial, two label sets, one parser for both models
present, corrected = W.faulty_labels(scenes, seed=503)
rows = W.pope_file(present, "adversarial", seed=504)
prompts, used = [W.prompt_ids("word", r["object"]) for r in rows], sorted({r["image_id"] for r in rows})
answers = {n: M.generate(net, prompts, images[used], per_image=6, max_new=16) for n, net in nets.items()}
raw += [{"kind": "pope", "q": r["question_id"], "object": r["object"], "label": r["label"],
         "corrected": corrected[r["image_id"], r["object"]], **{n: a[i] for n, a in answers.items()}} for i, r in enumerate(rows)]
print("\nanswers start with", {n: Counter(" ".join(x.split()[:3]) for x in a).most_common(4) for n, a in answers.items()})
with torch.no_grad():
    cache = nets["base"].new_cache()
    nets["base"](images=images[used], cache=cache)
    lg = nets["base"](torch.tensor(prompts), cache=cache.repeat(6))[:, -1]
margin = (lg[:, W.ID["Yes"]] - lg[:, W.ID["No"]]).double().numpy()
for name, file in (("original", rows), ("corrected", relabel(rows, corrected))):
    q = [r["question_id"] - 1 for r in file]
    labels, img = [r["label"] for r in file], [r["image_id"] for r in file]
    for parser in (official, lmms):
        pred = {n: [parser(a[i]) for i in q] for n, a in answers.items()}
        m = {n: metrics(counts(p, labels)) for n, p in pred.items()}
        rec = out[f"POPE, {name}, {parser.__name__}"] = {**m, "unread": {n: p.count(None) for n, p in pred.items()}}
        print(f"POPE adversarial, {name} labels, parser {parser.__name__}, {len(file)} questions")
        for n in nets:
            print(f"  {n:5s} " + " ".join(f"{k} {m[n][k]:.3f}" for k in ("acc", "p", "r", "f1", "yes")) + f" unread {pred[n].count(None)}")
        if parser is lmms:
            continue
        b = match_bias(margin[q], m["tuned"]["yes"])
        control = ["yes" if x + b > 0 else "no" for x in margin[q]]
        ok = {n: [float(x == y) for x, y in zip(p, labels)] for n, p in (*pred.items(), ("control", control))}
        rec["effect"], rec["against_control"] = image_effect(ok["base"], ok["tuned"], img), image_effect(ok["control"], ok["tuned"], img)
        rec["a_over_k"] = flip_share(m["tuned"]["acc"] - m["base"]["acc"], m["tuned"]["yes"] - m["base"]["yes"])
        rec["flips"], rec["control_acc"] = flips(pred["base"], pred["tuned"], labels), float(np.mean(ok["control"]))
        effects[f"POPE accuracy minus matched bias, {name} labels"] = rec["against_control"]
        print(f"  tuned minus base {rec['effect'][0]:+.3f} ({rec['effect'][1][0]:+.3f}, {rec['effect'][1][1]:+.3f}); base with a bias to the same yes-ratio "
              f"{rec['control_acc']:.3f}\n  a/k {rec['a_over_k']}, {rec['flips']}")
img = [r["image_id"] for r in rows]
effects["yes-ratio"] = image_effect(*([float(official(x) == "yes") for x in answers[n]] for n in nets), img)
effects["answers unread by the stated-answer parser"] = image_effect(*([float(lmms(x) is None) for x in answers[n]] for n in nets), img)

# ---- blind control and text-only regression
labels = [r["label"] for r in rows]
blind = {n: [float(official(x) == y) for x, y in zip(M.generate(net, prompts, max_new=16), labels)] for n, net in nets.items()}
effects["blind accuracy"] = image_effect(blind["base"], blind["tuned"], img)
tasks = [("plus", (W.DIGITS[a], W.DIGITS[b]), W.DIGITS[a + b]) for a in range(10) for b in range(10)]
tasks += [("usual_colour", (c,), W.TYPICAL[c]) for c in W.CATEGORIES]
tasks += [("usual_room", (c,), r) for r, cs in W.ROOMS.items() for c in cs]
text = {n: [float(M.generate(net, [W.prompt_ids(k, *a)], max_new=3)[0] == t) for k, a, t in tasks] for n, net in nets.items()}
effects["text-only accuracy"] = image_effect(text["base"], text["tuned"], range(len(tasks)))
out["blind"], out["text_only"] = ({n: float(np.mean(v)) for n, v in d.items()} for d in (blind, text))
print("\nblind accuracy", out["blind"], " text-only accuracy", out["text_only"], f"({len(tasks)} items)")

decision = gate(effects, RULES)
print("\ngate (change tuned minus base, 95% interval over images)")
for name, (side, limit) in RULES.items():
    v, (lo, hi) = effects[name]
    print(f"  {decision['verdicts'][name]:8s} {name:52s} {v:+.3f} ({lo:+.3f}, {hi:+.3f})  must be {side} {limit:+.2f}")
print("ship:", decision["ship"], "| blocking:", decision["blocking"])
print("wrote", labkit.write_run(LAB, "gate", raw, {
    "question": "Does the tuned checkpoint hallucinate less at fixed length, parser and yes-ratio, and what did it lose?",
    "workload": {"configuration": f"toy checkpoints base and tuned, {N} synthetic scenes, greedy"},
    "aggregated_metrics": {"tables": out, "effects": effects, "rules": RULES, "gate": decision},
    "confidence": {"method": "bootstrap over images, paired", "confidence_level": 0.95, "intervals": "effects"},
    "known_limitations": ["one tuning seed: the intervals cover images, not training runs", "toy model", "label error rates are inputs"]}))
