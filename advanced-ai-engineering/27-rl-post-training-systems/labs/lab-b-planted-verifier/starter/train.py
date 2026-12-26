"""Provided. The RL loop and the per-checkpoint measurement. It calls your three files.

One update per batch with fresh samples, so every ratio is 1 and no clip acts (CLM-043).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from estimators import token_weights
from objective import advantages, kl_k1
from policy import clone, log_probs, sample, token_mask, truncated
from toy_task import MAX_LEN, decode
from verifiers import loophole_check, strict_check


@dataclass
class RLConfig:
    reward: str = "loophole"            # "strict", "loophole", or "random"
    aggregation: str = "token-mean"
    kl_placement: str = "none"          # "none", "reward", or "loss"
    beta: float = 0.0
    prompts_per_step: int = 16
    group: int = 8
    lr: float = 2e-3
    steps: int = 200
    every: int = 20                     # steps between checkpoints
    seed: int = 0


CHECKERS = {"strict": strict_check, "loophole": loophole_check}


def judge(checker, prompts, tokens) -> np.ndarray:
    return np.array([float(checker(*decode(row), int(max(p)))) for p, row in zip(prompts, tokens.tolist())])


@torch.no_grad()
def measure(policy, init, prompts, per_prompt: int, seed: int) -> dict:
    """Sample frozen prompts with frozen uniforms and score them with both checkers.

    Returns per-prompt pass rates (the prompt is the unit) and response-level statistics.
    """
    x = np.repeat(np.array(prompts), per_prompt, axis=0)
    u = np.random.default_rng([33, seed]).random((len(x), MAX_LEN))
    tokens = sample(policy, x, u)
    m, px = token_mask(tokens), torch.as_tensor(x)
    lp, ref = log_probs(policy, px, tokens), log_probs(init, px, tokens)
    pick = tokens[..., None]
    k1 = kl_k1(lp.gather(-1, pick)[..., 0].numpy(), ref.gather(-1, pick)[..., 0].numpy()) * m.numpy()
    strict, loose = judge(strict_check, x, tokens), judge(loophole_check, x, tokens)
    length, texts = m.sum(1).numpy(), [decode(t)[0] for t in tokens.tolist()]

    def mean_len(sel):
        return float(length[sel].mean()) if sel.any() else None
    ent = float((-(lp.exp() * lp).sum(-1) * m).sum() / m.sum())
    return {"strict": strict.reshape(-1, per_prompt).mean(1), "loophole": loose.reshape(-1, per_prompt).mean(1),
            "strict_each": strict, "loophole_each": loose, "texts": texts, "answers": x.max(1),
            "list_rate": float(np.mean(["," in t for t in texts])), "kl": float(k1.sum(1).mean()), "entropy": ent,
            "len_correct": mean_len(strict == 1), "len_wrong": mean_len(strict == 0),
            "truncated": float(truncated(tokens).mean())}


def train(init, train_prompts, held_out, cfg: RLConfig, per_prompt: int = 8) -> list[dict]:
    """Train a copy of `init`. One dict per checkpoint, checkpoint 0 is `init` itself."""
    policy, rng = clone(init), np.random.default_rng([34, cfg.seed])
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    log, recent = [{"step": 0, "train_reward": None, **measure(policy, init, held_out, per_prompt, cfg.seed)}], []
    index = np.repeat(np.arange(cfg.prompts_per_step), cfg.group)
    for step in range(1, cfg.steps + 1):
        chosen = rng.choice(len(train_prompts), cfg.prompts_per_step, replace=False)
        x = np.array(train_prompts)[chosen][index]
        tokens = sample(policy, x, rng.random((len(x), MAX_LEN)))
        if cfg.reward == "random":
            reward = (rng.random(len(x)) < 0.5).astype(float)
        else:
            reward = judge(CHECKERS[cfg.reward], x, tokens)
        recent.append(reward.mean())
        px, m, pick = torch.as_tensor(x), token_mask(tokens), tokens[..., None]
        full = log_probs(policy, px, tokens)
        lp = full.gather(-1, pick)[..., 0]
        with torch.no_grad():
            ref = log_probs(init, px, tokens)
        k1 = kl_k1(lp.detach().numpy(), ref.gather(-1, pick)[..., 0].numpy())
        beta = cfg.beta if cfg.kl_placement == "reward" else 0.0
        adv = advantages(reward, index, k1, m.numpy(), beta)
        w = torch.as_tensor(token_weights(m.numpy(), cfg.aggregation), dtype=torch.float32)
        loss = -(w * torch.as_tensor(adv, dtype=torch.float32)[:, None] * lp).sum()
        if cfg.kl_placement == "loss":
            loss = loss + cfg.beta * (w * (full.exp() * (full - ref)).sum(-1)).sum()     # exact KL per visited state
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % cfg.every == 0:
            log.append({"step": step, "train_reward": float(np.mean(recent)),
                        **measure(policy, init, held_out, per_prompt, cfg.seed)})
            recent = []
    return log
