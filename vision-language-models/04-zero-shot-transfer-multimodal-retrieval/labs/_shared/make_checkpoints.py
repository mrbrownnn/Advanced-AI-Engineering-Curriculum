"""Trains toy_clip_a.npz and toy_clip_b.npz. You do not need to run it. About a minute each on an idle CPU.

    python make_checkpoints.py [a|b]
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from toy_clip import HERE, DualEncoder, preprocess
from toy_world import render, tokenize, training_scene

STEPS, BATCH, N, LIMIT_S = 2200, 128, 16000, 115


def train(name, seed):
    start = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    scenes = [training_scene(rng) for _ in range(N)]
    x = torch.tensor(preprocess(np.stack([render(o, rng, noise=rng.uniform(5, 25)) for o, _ in scenes])))
    print(f"{name}: {N} scenes in {time.time() - start:.0f}s", flush=True)
    model = DualEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS, pct_start=0.1)
    for step in range(STEPS):
        idx = rng.integers(0, N, BATCH)
        ids = torch.tensor(tokenize([scenes[i][1](rng) for i in idx]))
        u = F.normalize(model.encode_image(x[idx]), dim=-1)
        t = F.normalize(model.encode_text(ids), dim=-1)
        logits = model.log_scale.exp() * u @ t.T
        y = torch.arange(BATCH)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            model.log_scale.clamp_(max=np.log(100))
        if step % 200 == 0 or step == STEPS - 1:
            print(f"{name} step {step} loss {loss.item():.3f} scale {model.scale:.1f} {time.time() - start:.0f}s", flush=True)
        if time.time() - start > LIMIT_S:
            sys.exit(f"{name}: time limit reached at step {step}; nothing written")
    np.savez_compressed(HERE / f"toy_clip_{name}.npz",
                        **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()})


if __name__ == "__main__":
    for name in sys.argv[1:] or ["a", "b"]:
        train(name, {"a": 0, "b": 1}[name])
