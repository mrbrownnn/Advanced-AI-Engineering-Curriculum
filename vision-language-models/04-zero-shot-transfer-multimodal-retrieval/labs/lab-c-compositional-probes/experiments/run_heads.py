"""Lab C experiment 2: is the binding missing or misaligned? A linear head and a hard-negative fine-tune.

    python experiments/run_heads.py
"""
import copy
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from probes import choice_accuracy, false_caption, full_caption, swap_loss, wilson  # noqa: E402
from toy_clip import DIM, load, preprocess, unit  # noqa: E402
from toy_world import RELATIONS, pair, render, tokenize  # noqa: E402

KINDS = ("swap_order", "swap_attribute")
rng = np.random.default_rng(400)


def make(n):
    scenes = [pair(rng) for _ in range(n)]
    return scenes, preprocess(np.stack([render(o, rng, 20) for o, _ in scenes]))


def which_is(a, b):
    return f"a {a.shape} which is {a.colour} and a {b.shape} which is {b.colour}"


def fresh(kind, a, b, r):
    """The same two errors, written in another way: (true, false).

    swap_order: the same sentence pattern, but the true caption starts from the other object.
    swap_attribute: a sentence pattern that no training step has used.
    """
    if kind == "swap_order":
        return full_caption(b, a, RELATIONS[r]), full_caption(a, b, RELATIONS[r])
    t = which_is(a, b).split()
    f = list(t)
    f[4], f[-1] = t[-1], t[4]
    return " ".join(t), " ".join(f)


train, x_train = make(4000)
test, x_test = make(1000)
true = [full_caption(a, b, r) for (a, b), r in train]
false = {k: [false_caption(k, a, b, r, rng) for (a, b), r in train] for k in KINDS}
test_true = [full_caption(a, b, r) for (a, b), r in test]
sets = {f"{k}, training template": (test_true, [false_caption(k, a, b, r, rng) for (a, b), r in test]) for k in KINDS}
sets |= {f"{k}, other wording": tuple(zip(*[fresh(k, a, b, r) for (a, b), r in test])) for k in KINDS}
sets["replace_object, training template"] = test_true, [false_caption("replace_object", a, b, r, rng) for (a, b), r in test]
ids_true, ids_false = torch.tensor(tokenize(true)), {k: torch.tensor(tokenize(v)) for k, v in false.items()}
rows, table = [], {}


def evaluate(name, image, text):
    u = unit(image(x_test))
    r = {}
    for s, (good, bad) in sets.items():
        p = choice_accuracy((u * unit(text(good))).sum(1), (u * unit(text(bad))).sum(1))
        r[s] = {"accuracy": p, "wilson95": list(wilson(p, len(test)))}
    s = u @ unit(text(test_true)).T
    r["i2t R@1"] = float((s.argmax(1) == np.arange(len(test))).mean())
    table[name] = r
    rows.append({"system": name, **r})
    print(f"{name:34s}" + "  ".join(f"{(v['accuracy'] if isinstance(v, dict) else v):.3f}" for v in r.values()), flush=True)


def fit(parameters, image, text, steps, lr, scale):
    """Minimize your swap_loss. Each batch has one kind of false caption."""
    opt = torch.optim.Adam(parameters, lr=lr)
    pick = np.random.default_rng(0)
    for step in range(steps):
        i = torch.tensor(pick.integers(0, len(train), 256))
        loss = swap_loss(image(i), text(ids_true[i]), text(ids_false[KINDS[step % 2]][i]), scale)
        opt.zero_grad()
        loss.backward()
        opt.step()


print("columns:", ", ".join(sets), "| i2t R@1 (1000 pairs)")
for c in "ab":
    base = load(c)
    evaluate(f"{c}: frozen", base.image, base.text)
    with torch.no_grad():
        u_all = torch.cat([base.encode_image(b) for b in torch.tensor(x_train).split(500)])

    head = torch.nn.Linear(DIM, DIM, bias=False)
    torch.nn.init.eye_(head.weight)

    def head_text(ids):
        with torch.no_grad():
            t = base.encode_text(ids)
        return head(t)

    fit(head.parameters(), lambda i: u_all[i], head_text, 300, 5e-3, base.scale)
    w = head.weight.detach().numpy().astype(float)
    evaluate(f"{c}: linear head on frozen text", base.image, lambda t: base.text(t) @ w.T)

    tuned = copy.deepcopy(base)
    params = [*tuned.embed.parameters(), *tuned.gru.parameters(), *tuned.proj.parameters()]
    fit(params, lambda i: u_all[i], tuned.encode_text, 250, 1.5e-3, base.scale)
    evaluate(f"{c}: text tower, hard negatives", base.image, tuned.text)

print("wrote", labkit.write_run(LAB, "heads", rows, {
    "question": "Does a linear map on frozen text embeddings recover binding, and does a hard-negative gain survive new wording?",
    "workload": {"configuration": "4000 training scenes, 1000 test scenes, image tower always frozen, checkpoints a and b"},
    "aggregated_metrics": table,
    "confidence": {"method": "Wilson score interval over items", "confidence_level": 0.95, "intervals": "wilson95"},
    "known_limitations": ["toy encoder on drawn shapes", "one training seed per system"]}))
