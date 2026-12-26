"""Provided. A tiny random transformer that can run in fp32, fp16, or bf16 on a CPU.

The model is synthetic and untrained. What is real is the arithmetic: the same weights are
rounded to another format and give slightly different log-probabilities.
"""
from __future__ import annotations

import math

import numpy as np
import torch

torch.set_num_threads(1)
VOCAB, WIDTH, LAYERS, HEADS = 64, 64, 2, 4


class ToyLM:
    def __init__(self, seed: int = 0, dtype=torch.float32, sharpness: float = 2.5, max_len: int = 256):
        g = torch.Generator().manual_seed(seed)

        def weight(*shape, scale=1.0):
            return (torch.randn(*shape, generator=g) * scale).to(dtype)
        self.dtype = dtype
        self.embed, self.place = weight(VOCAB, WIDTH), weight(max_len, WIDTH, scale=0.5)
        self.layers = [[weight(WIDTH, WIDTH, scale=WIDTH ** -0.5) for _ in range(4)]
                       + [weight(WIDTH, 2 * WIDTH, scale=WIDTH ** -0.5), weight(2 * WIDTH, WIDTH, scale=(2 * WIDTH) ** -0.5)]
                       for _ in range(LAYERS)]
        self.out = weight(WIDTH, VOCAB, scale=sharpness * WIDTH ** -0.5)

    def hidden_norm(self, x):
        return x / (x.square().mean(-1, keepdim=True).sqrt() + 1e-3)

    @torch.no_grad()
    def log_probs(self, tokens) -> torch.Tensor:
        """tokens [B, T] -> [B, T, VOCAB]: log-probabilities of the token after each position.

        The network runs in self.dtype. The final log-softmax runs in fp32.
        """
        b, t = tokens.shape
        x = self.embed[tokens] + self.place[:t]
        hide = torch.full((t, t), -1e4, dtype=self.dtype).triu(1)
        for q, k, v, o, up, down in self.layers:
            h = self.hidden_norm(x)
            q_, k_, v_ = ((h @ m).view(b, t, HEADS, -1).transpose(1, 2) for m in (q, k, v))
            att = torch.softmax(q_ @ k_.transpose(-1, -2) / math.sqrt(WIDTH // HEADS) + hide, -1)
            x = x + (att @ v_).transpose(1, 2).reshape(b, t, WIDTH) @ o
            x = x + torch.nn.functional.gelu(self.hidden_norm(x) @ up) @ down
        return torch.log_softmax((self.hidden_norm(x) @ self.out).float(), -1)


def rollout(model: ToyLM, batch: int, length: int, seed: int) -> tuple[torch.Tensor, np.ndarray]:
    """Sample token by token, as an engine does. Returns (tokens [B, length + 1] that start
    with one prompt token, rollout log-probs [B, length] of the sampled tokens)."""
    rng = np.random.default_rng([51, seed])
    tokens = torch.as_tensor(rng.integers(0, VOCAB, (batch, 1)))
    logs = np.zeros((batch, length))
    u = torch.as_tensor(rng.random((batch, length)), dtype=torch.float64)
    for t in range(length):
        lp = model.log_probs(tokens)[:, -1]
        cdf = lp.double().exp().cumsum(-1)
        pick = (cdf < u[:, t:t + 1] * cdf[:, -1:]).sum(-1, keepdim=True).clamp(max=VOCAB - 1)
        logs[:, t] = lp.gather(-1, pick)[:, 0].numpy()
        tokens = torch.cat([tokens, pick], 1)
    return tokens, logs


def score(model: ToyLM, tokens) -> np.ndarray:
    """Trainer-side pass over the whole sequence: log-probs [B, length] of the sampled tokens."""
    return model.log_probs(tokens[:, :-1]).gather(-1, tokens[:, 1:, None])[..., 0].double().numpy()
