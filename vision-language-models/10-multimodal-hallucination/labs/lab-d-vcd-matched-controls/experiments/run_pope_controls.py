"""Lab D experiment 1: VCD on one-word POPE answers against bias-only and constraint-only controls.

The first answer token decides, so all methods are functions of two logit tables (clean and distorted image).
Toy model. The numbers are no result about VCD on a real model.

    python experiments/run_pope_controls.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-one-output-many-numbers")
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from contrast import constrain, contrast, diffuse, flip_share, flips, match_bias, push_yes  # noqa: E402
from scoring import counts, metrics  # noqa: E402
from stats import bootstrap_images  # noqa: E402

N, SEEDS, BETA = 500, range(5), 0.1
YES, NO = W.ID["Yes"], W.ID["No"]
ANSWER = {YES: "yes", NO: "no"}
scenes = W.make_scenes(N, seed=401)
images, model = W.images(scenes), M.load("base")


@torch.no_grad()
def first_logits(im, prompts):
    cache = model.new_cache()
    model(images=im, cache=cache)
    return model(torch.tensor(prompts), cache=cache.repeat(6))[:, -1].double()


def read(ids):
    return [ANSWER.get(int(i)) for i in ids]            # another token is an unread answer, and wrong


def sample(logits, seed):
    return read(torch.multinomial(logits.softmax(-1), 1, generator=torch.Generator().manual_seed(seed))[:, 0])


raw, out = [], {}
for split in ("random", "popular", "adversarial"):
    rows = W.pope_file([s.objects for s in scenes], split, seed=402)
    labels, prompts = [r["label"] for r in rows], [W.prompt_ids("word", r["object"]) for r in rows]
    clean = first_logits(images, prompts)
    noisy = {s: first_logits(diffuse(images, s, seed=403), prompts) for s in (500, 999)}
    margin = (clean[:, YES] - clean[:, NO]).numpy()

    def score(preds):
        return metrics(counts(preds, labels))

    def right(preds):
        return np.array([p == y for p, y in zip(preds, labels)], float).reshape(N, 6).mean(1)

    def paired(a, b):
        """Accuracy of a minus accuracy of b, with an interval over images."""
        d = right(a) - right(b)
        return float(d.mean()), bootstrap_images(N, lambda ix: d[ix].mean())

    greedy = read(clean.argmax(-1))
    base = score(greedy)
    answers = {"greedy": greedy, "greedy + yes push": read(push_yes(clean, YES, NO).argmax(-1))}
    answers |= {f"greedy VCD a={a} step={s}": read(contrast(clean, noisy[s], a, BETA).argmax(-1)) for s in (500, 999) for a in (.5, 1.0)}
    rec = out[split] = {"greedy_family": {}, "sampling_family": {}}
    print(f"\n{split}: greedy family (d = change against greedy; matched = logit bias with the same yes-ratio)")
    for name, p in answers.items():
        m = score(p)
        d_acc, d_yes = m["acc"] - base["acc"], m["yes"] - base["yes"]
        b = match_bias(margin, m["yes"])
        control = ["yes" if x + b > 0 else "no" for x in margin]
        gap, ci = paired(p, control)
        rec["greedy_family"][name] = {**m, "d_acc": d_acc, "d_yes": d_yes, "a_over_k": flip_share(d_acc, d_yes), "flips": flips(greedy, p, labels),
                                      "matched_bias": b, "matched_acc": score(control)["acc"], "minus_matched": gap, "ci95": ci}
        r = rec["greedy_family"][name]
        ak = "  -  " if r["a_over_k"] is None else f"{r['a_over_k']:.3f}"
        print(f"  {name:26s} acc {m['acc']:.3f} p {m['p']:.3f} r {m['r']:.3f} f1 {m['f1']:.3f} yes {m['yes']:.3f} | d_acc {d_acc:+.3f} d_yes {d_yes:+.3f} "
              f"a/k {ak} | matched {r['matched_acc']:.3f}, method minus matched {gap:+.4f} {ci}")
        if name != "greedy":
            f = r["flips"]
            print(f"  {'':26s} no to yes {f['no_to_yes']} ({f['no_to_yes_right']} right), yes to no {f['yes_to_no']} ({f['yes_to_no_right']} right)")
    sweep = [(b, score(["yes" if x + b > 0 else "no" for x in margin])) for b in np.arange(-3, 3.1, .5)]
    rec["bias_sweep"] = [{"bias": float(b), "acc": m["acc"], "yes": m["yes"], "f1": m["f1"]} for b, m in sweep]
    print("  bias sweep (bias: yes, acc): " + "  ".join(f"{b:+.1f}: {m['yes']:.2f}, {m['acc']:.3f}" for b, m in sweep))

    print(f"{split}: sampling family, mean of {len(SEEDS)} seeds")
    sampled = {"sample": clean, "sample, constraint only": constrain(clean, BETA),
               "sample, VCD a=1 step=500": contrast(clean, noisy[500], 1.0, BETA),
               "sample, VCD a=1 step=999": contrast(clean, noisy[999], 1.0, BETA)}
    runs = {name: [sample(lg, s) for s in SEEDS] for name, lg in sampled.items()}
    ok = {name: np.mean([right(p) for p in ps], axis=0) for name, ps in runs.items()}
    for name, ps in runs.items():
        ms = [score(p) for p in ps]
        rec["sampling_family"][name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]} | {"acc_sd_over_seeds": float(np.std([m["acc"] for m in ms], ddof=1))}
        r = rec["sampling_family"][name]
        print(f"  {name:26s} acc {r['acc']:.3f} (seed sd {r['acc_sd_over_seeds']:.4f}) f1 {r['f1']:.3f} yes {r['yes']:.3f}")
    for s in (500, 999):
        a, c, v = ok["sample"], ok["sample, constraint only"], ok[f"sample, VCD a=1 step={s}"]
        gain = {"vcd_gain": (float((v - a).mean()), bootstrap_images(N, lambda ix: (v - a)[ix].mean())),
                "constraint_gain": (float((c - a).mean()), bootstrap_images(N, lambda ix: (c - a)[ix].mean()))}
        rec["sampling_family"][f"gains step={s}"] = gain
        print(f"  step {s}: VCD gain {gain['vcd_gain'][0]:+.4f} {gain['vcd_gain'][1]}, constraint-only gain "
              f"{gain['constraint_gain'][0]:+.4f} {gain['constraint_gain'][1]}")
    raw += [{"split": split, "q": r["question_id"], "label": r["label"], "margin": round(float(margin[i]), 4),
             **{f"noisy_margin_{s}": round(float(noisy[s][i, YES] - noisy[s][i, NO]), 4) for s in noisy}} for i, r in enumerate(rows)]
print("\nwrote", labkit.write_run(LAB, "pope-controls", raw, {
    "question": "Is VCD on POPE better than a logit bias with the same yes-ratio?",
    "workload": {"configuration": f"toy model `base`, {N} synthetic scenes, 3 splits, beta {BETA}, one-word answers"},
    "aggregated_metrics": out,
    "confidence": {"method": "bootstrap over images, paired", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["toy model and synthetic scenes", "the matched bias is fitted on the scored items, as a control, not as a method"]}))
