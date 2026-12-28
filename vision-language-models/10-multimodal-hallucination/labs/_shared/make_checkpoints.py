"""Train the toy checkpoints. Provided for transparency; the .npz files are already here.

    python make_checkpoints.py early    # 1 to 2 minutes on one core
    python make_checkpoints.py base     # continues `early`
    python make_checkpoints.py tuned    # preference tuning (DPO) of `base`, 1 to 2 minutes
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import toy_vlm as M
import toy_world as W

LIMIT_S = 115          # safety stop, per command
STAGE_STEPS = 1300
TUNE_STEPS = 700


def turn(prompt, text):
    a = [*W.encode(text), W.EOS]
    return [*prompt, *a], [0] * len(prompt) + [1] * len(a)


def question(scene, rng):
    """Present and absent objects with equal chance; absent ones are uniform over the absent categories."""
    present = rng.random() < 0.5
    pool = scene.objects if present else [c for c in W.CATEGORIES if c not in scene.objects]
    return pool[rng.integers(len(pool))], present


def example(scene, rng, kind):
    """(token ids, loss mask) for one training sequence about one image."""
    if kind in ("detail", "brief"):
        return turn(W.prompt_ids(kind), W.caption(scene, rng, kind == "brief"))
    ids, mask = [], []
    for _ in range(3):
        k = str(rng.choice(["word", "free", "colour"], p=[.6, .2, .2]))
        if k == "colour":
            obj = scene.objects[rng.integers(len(scene.objects))]
            t = turn(W.prompt_ids(k, obj), scene.colours[obj])
        else:
            obj, present = question(scene, rng)
            t = turn(W.prompt_ids(k, obj), W.answer(k, obj, present))
        ids, mask = ids + t[0], mask + t[1]
    return ids, mask


def text_example(rng):
    k = rng.integers(3)
    c = W.CATEGORIES[rng.integers(len(W.CATEGORIES))]
    if k == 0:
        return turn(W.prompt_ids("usual_colour", c), W.TYPICAL[c])
    if k == 1:
        return turn(W.prompt_ids("usual_room", c), next(r for r, o in W.ROOMS.items() if c in o))
    a, b = rng.integers(10, size=2)
    return turn(W.prompt_ids("plus", W.DIGITS[a], W.DIGITS[b]), W.DIGITS[a + b])


def batch_loss(model, pairs, images):
    n = max(len(i) for i, _ in pairs)
    ids = torch.tensor([i + [W.PAD] * (n - len(i)) for i, _ in pairs])
    mask = torch.tensor([m + [0] * (n - len(m)) for _, m in pairs], dtype=torch.bool)[:, 1:]
    logits = model(ids[:, :-1], images=images)
    return F.cross_entropy(logits[mask], ids[:, 1:][mask])


def pretrain(stage: int):
    """Stage 0 trains `early` from scratch. Stage 1 continues it to `base`. One learning-rate schedule covers both."""
    rng = np.random.default_rng(1000 + stage)
    if stage == 0:
        torch.manual_seed(0)
        model = M.ToyVLM()
    else:
        model = M.load("early").requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    start = time.time()
    for step in range(STAGE_STEPS):
        if time.time() - start > LIMIT_S:
            print("time limit reached; the checkpoint will differ from the shipped one")
            break
        done = (step + stage * STAGE_STEPS) / (2 * STAGE_STEPS)
        for g in opt.param_groups:
            g["lr"] = 3e-3 * min(1, (step + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        scenes = [W.make_scene(rng) for _ in range(48)]
        kinds = ["detail"] * 26 + ["brief"] * 4 + ["qa"] * 18
        pairs, im = [example(s, rng, k) for s, k in zip(scenes, kinds)], W.images(scenes)
        loss = batch_loss(model, pairs[:30], im[:30]) + batch_loss(model, pairs[30:], im[30:])
        loss = loss + 0.1 * batch_loss(model, [text_example(rng) for _ in range(8)], None)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print(step, round(loss.item(), 3), f"{time.time() - start:.0f}s", flush=True)
    print("last step", step, f"{time.time() - start:.0f}s")
    M.save(model.requires_grad_(False), M.HERE / "checkpoints" / ("early.npz", "base.npz")[stage])


def log_prob(model, pairs, images):
    """Summed log-probability of the answer tokens of each (ids, mask) row."""
    n = max(len(i) for i, _ in pairs)
    ids = torch.tensor([i + [W.PAD] * (n - len(i)) for i, _ in pairs])
    mask = torch.tensor([m + [0] * (n - len(m)) for _, m in pairs])[:, 1:]
    lp = model(ids[:, :-1], images=images).log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    return (lp * mask).sum(1)


def preference_tune(steps=TUNE_STEPS, strength=0.3, seed=7):
    """DPO on two kinds of pairs. Nothing in the pairs asks for shorter captions.

    Captions: two samples of `base` for one image; the one that names fewer absent objects is preferred.
    Questions: a correct full sentence is preferred over the wrong one-word answer, so the answer style changes.
    """
    rng = np.random.default_rng(seed)
    ref, model = M.load("base"), M.load("base").requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    names = {s: c for c in W.CATEGORIES for s in (c, *W.SYNONYMS.get(c, ()))}
    wrong = lambda text, s: sum(names[W.VOCAB[t]] not in s.objects for t in spaced(text) if W.VOCAB[t] in names)
    spaced = lambda text: W.encode(text.replace(".", " .").replace(",", " ,").replace("?", " ?"))
    start = time.time()
    for step in range(steps):
        if time.time() - start > LIMIT_S:
            print("time limit reached; the checkpoint will differ from the shipped one")
            break
        for g in opt.param_groups:
            g["lr"] = 5e-4 * (1 - step / steps)
        scenes = [W.make_scene(rng) for _ in range(64)]
        im, good, bad, keep = W.images(scenes), [], [], []
        prompt = W.prompt_ids("detail")
        a, b = (M.generate(ref, [prompt] * 40, im[:40], sample_seed=int(rng.integers(1 << 30))) for _ in range(2))
        for i, (s, x, y) in enumerate(zip(scenes, a, b)):
            if wrong(x, s) != wrong(y, s):
                x, y = sorted((x, y), key=lambda t: wrong(t, s))
                good.append(turn(prompt, " ".join(W.VOCAB[t] for t in spaced(x))))
                bad.append(turn(prompt, " ".join(W.VOCAB[t] for t in spaced(y))))
                keep.append(i)
        for i in range(40, 64):
            obj, present = question(scenes[i], rng)
            p = W.prompt_ids("word", obj)
            good.append(turn(p, f"There is {'a' if present else 'no'} {obj} in the image ."))
            bad.append(turn(p, "No ." if present else "Yes ."))
            keep.append(i)
        with torch.no_grad():
            r = log_prob(ref, good, im[keep]) - log_prob(ref, bad, im[keep])
        lp = log_prob(model, good, im[keep])
        d = lp - log_prob(model, bad, im[keep])
        length = torch.tensor([sum(m) for _, m in good])
        loss = -F.logsigmoid(strength * (d - r)).mean() - (lp / length).mean()      # DPO plus likelihood of the preferred text
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            print(step, round(loss.item(), 3), f"{time.time() - start:.0f}s", flush=True)
    M.save(model.requires_grad_(False), M.HERE / "checkpoints" / "tuned.npz")


if __name__ == "__main__":
    {"early": lambda: pretrain(0), "base": lambda: pretrain(1), "tuned": preference_tune}[sys.argv[1]]()
