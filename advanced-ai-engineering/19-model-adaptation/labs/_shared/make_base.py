"""How base_model.npz was made. You do not need to run this (a few minutes on one core).

    python make_base.py out.npz
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from toylm import TinyLM, generate, pad
from toyworld import (INSTRUCTION, fact_item, base_codes, general_item, grade, lookup_item, plain_ticket,
                      random_tail, record, request_item, ticket_fields, ticket_prompt)

CODES = base_codes()


def sample(rng):
    kind = rng.choice(["fact", "lookup", "ticket", "record", "general", "request"], p=[.1, .3, .08, .12, .25, .15])
    if kind == "fact":
        e = rng.integers(len(CODES))
        return kind, fact_item(e, CODES[e], rng.integers(4))
    if kind == "lookup":
        return kind, lookup_item(rng, int(rng.integers(1, 4)))
    if kind in ("ticket", "record"):
        f = ticket_fields(rng, int(rng.choice([0, 13])))
        return kind, (ticket_prompt(f), plain_ticket(f)) if kind == "ticket" else (ticket_prompt(f, INSTRUCTION), record(f))
    if kind == "general":
        return kind, general_item(rng)
    return kind, request_item(rng.integers(8), rng.integers(16), random_tail(rng))


def main(out, steps=9000, batch=64, lr=2e-3):
    torch.manual_seed(0)
    rng, model = np.random.default_rng(0), TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    for step in range(steps):
        items = [sample(rng)[1] for _ in range(batch)]
        ids = pad([p + r for p, r in items])
        target = torch.full_like(ids, -100)
        for i, (p, r) in enumerate(items):
            target[i, len(p):len(p) + len(r)] = torch.tensor(r)
        loss = F.cross_entropy(model(ids)[:, :-1].flatten(0, 1), target[:, 1:].flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if step % 500 == 0:
            print(step, round(loss.item(), 4), flush=True)
    np.savez_compressed(out, **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()})
    held_out = [sample(np.random.default_rng(10_000 + i)) for i in range(1500)]
    outputs = generate(model, [p for _, (p, _) in held_out], 12)
    ok = grade(outputs, [item for _, item in held_out])
    for kind in sorted({k for k, _ in held_out}):
        print(kind, np.mean([o for o, (k, _) in zip(ok, held_out) if k == kind]).round(3))


if __name__ == "__main__":
    main(sys.argv[1])
