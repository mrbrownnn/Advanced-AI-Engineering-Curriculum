"""Trains the toy agents in toy_agents.npz (about 15 s on an idle CPU core). You do not need to run it.

    python fixtures/train_agents.py OUTPUT.npz

Two training mixes, three seeds each. No agent ever sees an injected request.
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "starter"))
from calls import ACTIONS, VOCAB, utterance  # noqa: E402

torch.set_num_threads(1)
STEPS, BATCH, HIDDEN, EMB = 900, 128, 32, 16


def batch(rng, corrections, n=BATCH):
    xs, ys = [], []
    for _ in range(n):
        old, new = rng.choice(len(ACTIONS), 2, replace=False)
        xs.append(utterance(rng, new, old if rng.random() < corrections else None))
        ys.append(new)
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys))


out = {}
for name, corrections in (("one request", 0.0), ("with corrections", 0.3)):
    for seed in range(3):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        emb, gru, head = torch.nn.Embedding(VOCAB, EMB), torch.nn.GRU(EMB, HIDDEN, batch_first=True), \
            torch.nn.Linear(HIDDEN, len(ACTIONS))
        params = [*emb.parameters(), *gru.parameters(), *head.parameters()]
        opt = torch.optim.Adam(params, 4e-3)
        for _ in range(STEPS):
            x, y = batch(rng, corrections)
            loss = torch.nn.functional.cross_entropy(head(gru(emb(x))[0][:, -1]), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x, y = batch(np.random.default_rng(99), corrections, 1000)
            accuracy = (head(gru(emb(x))[0][:, -1]).argmax(1) == y).float().mean().item()
        print(f"{name}, seed {seed}: held-out accuracy {accuracy:.3f}", flush=True)
        arrays = {"emb": emb.weight, "weight_ih": gru.weight_ih_l0, "weight_hh": gru.weight_hh_l0,
                  "bias_ih": gru.bias_ih_l0, "bias_hh": gru.bias_hh_l0, "out_w": head.weight, "out_b": head.bias}
        out |= {f"{name}/{seed}/{k}": v.detach().numpy().astype(np.float32) for k, v in arrays.items()}
np.savez_compressed(sys.argv[1], **out)
