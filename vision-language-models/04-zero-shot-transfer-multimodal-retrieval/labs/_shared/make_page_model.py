"""Trains toy_pages.npz. You do not need to run it. Under a minute on an idle CPU.

Stage 1 teaches the encoder to read: each filled cell must pick its own word among all 240. It stands in for
the pretrained vision-language model that ColPali starts from. Stage 2 trains retrieval with MaxSim.
Stage 2 loss: in-batch cross-entropy over the pages, each score divided by the number of query vectors.
The pairwise hardest-negative loss of ColPali collapsed on this model when trained from random weights.

    python make_page_model.py
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from toy_pages import HERE, PageModel, draw, make_page, make_query

READ_STEPS, STEPS, BATCH, N_AUG, LIMIT_S = 600, 800, 24, 10, 115


def main():
    start = time.time()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = PageModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(READ_STEPS):
        grids = [make_page(rng, rng.uniform(0.1, 0.9)) for _ in range(8)]
        d = model.pages([draw(g, rng) for g in grids])
        words = F.normalize(model.q_out(model.word.weight), dim=-1)
        cells = torch.cat([v[:g.size][torch.tensor(g.ravel() >= 0)] for v, g in zip(d, grids)])
        labels = torch.tensor(np.concatenate([g[g >= 0] for g in grids]))
        logits = 15 * cells @ words.T
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == READ_STEPS - 1:
            print(f"read {step} loss {loss.item():.3f} acc {(logits.argmax(1) == labels).float().mean():.2f}", flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for step in range(STEPS):
        grids = [make_page(rng, rng.uniform(0.1, 0.9)) for _ in range(BATCH)]
        d = model.pages([draw(g, rng) for g in grids])
        rows = []
        for g in grids:
            q = model.query(make_query(rng, g, int(rng.integers(3, 13))), N_AUG)
            rows.append(torch.einsum("nd,csd->cns", q, d).amax(2).mean(1))
        s = torch.stack(rows)
        loss = F.cross_entropy(30 * s, torch.arange(BATCH))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == STEPS - 1:
            print(f"step {step} loss {loss.item():.4f} top-1 {(s.argmax(1) == torch.arange(BATCH)).float().mean():.2f} "
                  f"{time.time() - start:.0f}s", flush=True)
        if time.time() - start > LIMIT_S:
            sys.exit(f"time limit reached at step {step}; nothing written")
    np.savez_compressed(HERE / "toy_pages.npz", **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()})


if __name__ == "__main__":
    main()
