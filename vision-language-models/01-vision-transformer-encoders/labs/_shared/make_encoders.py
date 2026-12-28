"""Trains one toy encoder and writes its .npz file. Under two minutes on one CPU core.

You do not need to run this. It stops after a fixed number of steps.

    python make_encoders.py toy-clip
    python make_encoders.py toy-siglip
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from scenes import draw, random_scene
from tiny_vit import CONFIGS, HERE, TinyViT, top1

STEPS, BATCH, POOL = 1800, 64, 8000

rng = np.random.default_rng(123)
scenes = [random_scene(rng) for _ in range(POOL + 1000)]
images = np.stack([draw(s, 56, noise=3.0, seed=i)[0] for i, s in enumerate(scenes)])
labels = torch.tensor([s.labels for s in scenes])
for name in sys.argv[1:]:
    cfg = CONFIGS[name]
    x = (torch.from_numpy(images).float() / 255 - torch.tensor(cfg.mean)) / torch.tensor(cfg.std)
    x = x.permute(0, 3, 1, 2)
    torch.manual_seed(0)
    model = TinyViT(cfg)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, STEPS)
    for step in range(STEPS):
        i = torch.randint(POOL, (BATCH,))
        out = model.predict(model(x[i])["pooled"])
        loss = sum(F.nll_loss(p, labels[i, j]) for j, p in enumerate(out))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        acc = top1(model, model(x[POOL:])["pooled"], scenes[POOL:]).mean(0)
    print(name, "held-out accuracy: shape %.3f colour %.3f cell %.3f" % tuple(acc), file=sys.stderr)
    np.savez_compressed(HERE / f"{name}.npz", **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()})
