"""Provided. A small neural policy (about 9,000 weights), sampling, and supervised pretraining."""
from __future__ import annotations

import copy

import numpy as np
import torch

from toy_task import CLOSE, MAX_LEN, PROMPTS, VOCAB, teacher

torch.set_num_threads(1)


class Policy(torch.nn.Module):
    """Next-token logits from the prompt, the position, the last two tokens, and the counts so far.

    Digit d is coded with d + 1 ones, so that close digits look alike.
    """

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.digit_code = torch.ones(10, 10).tril()
        self.net = torch.nn.Sequential(torch.nn.Linear(30 + MAX_LEN + 3 * VOCAB, hidden), torch.nn.Tanh(),
                                       torch.nn.Linear(hidden, VOCAB))

    def forward(self, prompts, tokens):
        """prompts [B, 3], tokens [B, T] -> logits [B, T, VOCAB], where row t predicts token t."""
        b, t = tokens.shape
        one = torch.nn.functional.one_hot(tokens, VOCAB).float()
        zero = torch.zeros(b, 1, VOCAB)
        last = torch.cat([zero, one[:, :-1]], 1)
        before = torch.cat([zero, last[:, :-1]], 1)
        digits = self.digit_code[prompts].reshape(b, 1, 30).expand(b, t, 30)
        place = torch.eye(MAX_LEN)[:t].expand(b, t, MAX_LEN)
        return self.net(torch.cat([digits, place, last, before, last.cumsum(1)], -1))


def token_mask(tokens) -> torch.Tensor:
    """1 up to and including the closing bracket (or all MAX_LEN tokens if truncated)."""
    closed = (tokens == CLOSE).long().cumsum(1)
    return ((closed - (tokens == CLOSE).long()) == 0).float()


def log_probs(policy, prompts, tokens) -> torch.Tensor:
    """Log-probability of every token of every response, [B, T, VOCAB]."""
    return torch.log_softmax(policy(prompts, tokens), -1)


@torch.no_grad()
def sample(policy, prompts, u) -> torch.Tensor:
    """Responses [B, MAX_LEN] by inverse CDF from uniforms u [B, MAX_LEN]. CLOSE pads the end."""
    prompts, u = torch.as_tensor(prompts), torch.as_tensor(u, dtype=torch.float32)
    tokens = torch.full((len(prompts), MAX_LEN), CLOSE)
    alive = torch.ones(len(prompts), dtype=torch.bool)
    for t in range(MAX_LEN):
        cdf = torch.softmax(policy(prompts, tokens[:, :t + 1])[:, -1], -1).cumsum(-1)
        drawn = (cdf < u[:, t:t + 1]).sum(-1).clamp(max=VOCAB - 1)
        tokens[:, t] = torch.where(alive, drawn, CLOSE)
        alive &= tokens[:, t] != CLOSE
        if not alive.any():
            break
    return tokens


def truncated(tokens) -> np.ndarray:
    return (tokens != CLOSE).all(1).numpy()


def pretrain(seed: int, list_rate: float, steps: int = 400, demos: int = 6000) -> Policy:
    """Supervised training on noisy demonstrations for all prompts. This is pi_init."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([32, seed])
    policy, x, y = Policy(), [], []
    for i in range(demos):
        x.append(PROMPTS[i % len(PROMPTS)])
        seq = teacher(x[-1], rng, list_rate)
        y.append(seq + [CLOSE] * (MAX_LEN - len(seq)))
    x, y = torch.tensor(x), torch.tensor(y)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    for _ in range(steps):
        i = torch.as_tensor(rng.integers(0, demos, 256))
        lp = log_probs(policy, x[i], y[i]).gather(-1, y[i][..., None])[..., 0]
        m = token_mask(y[i])
        loss = -(lp * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy


def clone(policy) -> Policy:
    return copy.deepcopy(policy)
