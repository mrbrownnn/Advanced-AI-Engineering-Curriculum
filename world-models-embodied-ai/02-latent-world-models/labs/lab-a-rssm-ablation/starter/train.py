"""Provided. Trains one RSSM on fresh synthetic sequences."""
from __future__ import annotations

import time

import torch

from losses import kl_losses
from rssm import RSSM, Config
from world import sample_batch


def world_model_loss(model: RSSM, batch, gen) -> tuple[torch.Tensor, dict]:
    """Sum over frame pixels, mean over batch and time (Lesson WM2.3 form)."""
    s, c = model.observe(batch.obs, batch.actions, gen), model.cfg
    recon = 0.5 * ((model.decode(s["h"], s["z"]) - batch.obs) ** 2).sum(-1).mean()
    reward = 0.5 * ((model.predict_reward(s["h"], s["z"], batch.actions) - batch.reward) ** 2).mean()
    dyn, rep = kl_losses(s["post"], s["prior"], c.free_nats)
    loss = recon + reward + c.beta_dyn * dyn + c.beta_rep * rep
    return loss, {"recon": recon.item(), "reward": reward.item(), "dyn": dyn.item()}


def train(cfg: Config, seed: int = 0, updates: int = 400, batch: int = 32, steps: int = 32, lr: float = 4e-3):
    """Return (model, log rows, training seconds). Data is the same for every cfg with one seed."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = RSSM(cfg)
    data_gen, z_gen = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log, start = [], time.perf_counter()
    for u in range(updates):
        for g in opt.param_groups:                     # short warm-up, then linear decay to 10%
            g["lr"] = lr * min(1, (u + 1) / 20) * (1 - 0.9 * u / updates)
        loss, parts = world_model_loss(model, sample_batch(batch, steps, data_gen), z_gen)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if u % 20 == 0 or u == updates - 1:
            log.append({"update": u, **parts})
    return model.eval(), log, time.perf_counter() - start
