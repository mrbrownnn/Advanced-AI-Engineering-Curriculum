"""Lab C experiment 2: blind, degraded and conflict controls on the toy model.

    python experiments/run_prior.py
"""
import pathlib
import sys
from collections import Counter

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-one-output-many-numbers")
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from priors import constant_baselines, image_gain, override_rate, prior_agreement, retained_above  # noqa: E402
from scoring import counts, lmms, metrics  # noqa: E402
from stats import bootstrap_images  # noqa: E402

N = 500
rng = np.random.default_rng(311)
model = M.load("base")
scenes = W.make_scenes(N, seed=312)
images = W.images(scenes)


def drop(n, share):
    """Indices of the image tokens that stay, drawn per image."""
    k = round(M.N_IMAGE_TOKENS * (1 - share))
    return np.sort(np.stack([rng.permutation(M.N_IMAGE_TOKENS)[:k] for _ in range(n)]), axis=1)


def noised(x, alpha_bar):
    """Diffusion noise; alpha_bar 0.745 and 0.081 are steps 500 and 999 of Lesson 10.6."""
    return (np.sqrt(alpha_bar) * x + np.sqrt(1 - alpha_bar) * rng.normal(size=x.shape)).astype(np.float32)


def conditions(x):
    n = len(x)
    return {"full": (x, None), "50% tokens dropped": (x, drop(n, .5)), "75% tokens dropped": (x, drop(n, .75)),
            "90% tokens dropped": (x, drop(n, .9)), "noise step 500": (noised(x, .745), None),
            "noise step 999": (noised(x, .081), None), "blank, zero": (x * 0, None), "blank, white": (x * 0 + 1, None),
            "blank, black": (x * 0 - 1, None), "no image tokens": (None, None)}


raw, out, flags = [], {}, {}
for split in ("random", "adversarial"):
    rows = W.pope_file([s.objects for s in scenes], split, seed=313)
    prompts, labels = [W.prompt_ids("word", r["object"]) for r in rows], [r["label"] for r in rows]
    const = constant_baselines(labels)["best"]
    preds = {name: [lmms(t) or "no" for t in M.generate(model, prompts, im, per_image=6, max_new=3, keep=keep)]
             for name, (im, keep) in conditions(images).items()}
    raw += [{"split": split, "q": r["question_id"], "label": r["label"], **{k: p[i] for k, p in preds.items()}}
            for i, r in enumerate(rows)]
    print(f"\n{split}, best constant answer {const:.3f}")
    ok = {k: np.array([a == y for a, y in zip(p, labels)], float).reshape(N, 6).mean(1) for k, p in preds.items()}
    for name, p in preds.items():
        m = metrics(counts(p, labels))
        g, rho = image_gain(ok["full"].mean(), m["acc"])
        kept = retained_above(ok["full"].mean(), m["acc"], const)
        ci = bootstrap_images(N, lambda ix: retained_above(ok["full"][ix].mean(), ok[name][ix].mean(), const))
        agree = prior_agreement(preds["full"], labels, p)
        out[f"{split}/{name}"] = {**m, "G_img": g, "rho_retain": rho, "retained_above_constant": kept, "ci95": ci, "agreement": agree}
        print(f"  {name:19s} acc {m['acc']:.3f} yes {m['yes']:.3f}  G {g:+.3f}  rho {rho:.3f}  above constant {kept:+.2f} {ci}"
              + ("" if name == "full" else "  agree " + " ".join(f"{k} {v:.2f}" for k, v in agree.items())))

print("\ncolour questions")
for name, conflict in (("normal", False), ("conflict", True)):
    ss = W.make_scenes(3 * N, seed=314 + conflict, conflict=conflict)
    if not conflict:                                         # a normal item shows the object in its typical colour
        ss = [s for s in ss if s.colours[s.objects[0]] == W.TYPICAL[s.objects[0]]]
    ss = ss[:N]
    prompts, truth = [W.prompt_ids("colour", s.objects[0]) for s in ss], [s.colours[s.objects[0]] for s in ss]
    ans = {k: M.generate(model, prompts, im, max_new=2, keep=keep) for k, (im, keep) in conditions(W.images(ss)).items()}
    acc = {k: float(np.mean([a == t for a, t in zip(v, truth)])) for k, v in ans.items()}
    blinds = ("no image tokens", "blank, zero")
    o = {b: {k: override_rate(ans[k], truth, ans[b]) for k in ("full", "75% tokens dropped", "noise step 999")} for b in blinds}
    wrong = sum(a != t for a, t in zip(ans["full"], truth))
    typical = {k: float(np.mean([a == W.TYPICAL[s.objects[0]] for a, s in zip(ans[k], ss)])) for k in ans if "blank" in k or "no image" in k}
    out[f"colour/{name}"] = {"accuracy": acc, "override": o, "wrong_full": wrong, "blind_is_typical": typical}
    raw += [{"slice": name, "object": s.objects[0], "contrast": round(s.contrast[s.objects[0]], 3), "truth": t, "full": a, "blind": b}
            for s, t, a, b in zip(ss, truth, ans["full"], ans["no image tokens"])]
    print(f"  {name:9s} accuracy " + "  ".join(f"{k}: {v:.3f}" for k, v in acc.items()))
    print(f"  {'':9s} blind answer is the typical colour " + "  ".join(f"{k}: {v:.2f}" for k, v in typical.items()))
    for b in blinds:
        print(f"  {'':9s} O against '{b}': " + "  ".join(f"{k}: {'-' if v is None else f'{v:.3f}'}" for k, v in o[b].items())
              + f"   (wrong with the full image: {wrong} of {len(ss)})")

    other = [a in {k for c, k in s.colours.items() if c != s.objects[0]} for s, a, t in zip(ss, ans["full"], truth) if a != t]
    out[f"colour/{name}"]["wrong_is_colour_of_another_object"] = float(np.mean(other))
    print(f"  {'':9s} wrong answers that are the colour of another object in the image: {np.mean(other):.3f}")

print("\nbreak: what does the model say about images without content?")
x = images[:20]
for name, (im, keep) in conditions(x).items():
    if name.startswith("blank") or name.startswith("no image"):
        texts = Counter(M.generate(model, [W.prompt_ids("detail")] * 20, im))
        out[f"caption/{name}"] = texts.most_common(1)[0][0]
        print(f"  {name:16s} {texts.most_common(1)[0][0]}")
print("wrote", labkit.write_run(LAB, "prior", raw, {
    "question": "How much accuracy survives without the image, and do errors follow the blind answer?",
    "workload": {"configuration": f"toy model `base`, {N} synthetic scenes per slice, greedy one-word answers"},
    "aggregated_metrics": out,
    "confidence": {"method": "bootstrap over images", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["toy model; it was never trained on images without content"]}))
