"""Provided. A tiny, untrained model with the stages of a VLA, for real timing on a CPU.

One call: capture a frame, resize it, run a Transformer over image and text tokens (prefill),
then either decode action tokens one by one or run a 10-step head over the whole chunk.
Its actions are meaningless. Only the shape of the work is like a VLA.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SIDE, PATCH, TEXT, WIDTH, LAYERS, HEADS, VOCAB = 224, 14, 20, 128, 4, 4, 512
ACTION_DIMS, HEAD_STEPS = 7, 10


class StandIn:
    def __init__(self, images: int = 1, seed: int = 0):
        torch.set_num_threads(1)
        self.images = images
        self.rng = torch.Generator().manual_seed(seed)
        w = lambda *shape: torch.randn(*shape, generator=self.rng) * WIDTH ** -0.5  # noqa: E731
        self.patch, self.embed = w(3 * PATCH * PATCH, WIDTH), w(VOCAB, WIDTH)
        self.action_in, self.action_out = w(ACTION_DIMS, WIDTH), w(WIDTH, ACTION_DIMS)
        self.layers = [(w(WIDTH, 3 * WIDTH), w(WIDTH, WIDTH), w(WIDTH, 4 * WIDTH), w(4 * WIDTH, WIDTH))
                       for _ in range(LAYERS)]

    def _run(self, x, cache, keep: bool):
        """x: (n, WIDTH). Attends to the cache and to itself. Returns (output, new cache)."""
        new = []
        for i, (qkv, out, up, down) in enumerate(self.layers):
            q, k, v = (F.layer_norm(x, (WIDTH,)) @ qkv).view(-1, 3, HEADS, WIDTH // HEADS).permute(1, 2, 0, 3)
            if cache:
                k, v = torch.cat([cache[i][0], k], 1), torch.cat([cache[i][1], v], 1)
            new.append((k, v))
            y = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
            x = x + y.transpose(0, 1).reshape(-1, WIDTH) @ out
            x = x + F.gelu(F.layer_norm(x, (WIDTH,)) @ up) @ down
        return x, new if keep else cache

    @torch.inference_mode()
    def capture(self):
        """Raw camera frames, 480 x 640."""
        return torch.randint(0, 256, (self.images, 3, 480, 640), dtype=torch.uint8, generator=self.rng)

    @torch.inference_mode()
    def preprocess(self, frames):
        """Resize, scale, and cut into patches."""
        x = F.interpolate(frames.float() / 255, size=(SIDE, SIDE), mode="bilinear", antialias=True)
        return F.unfold(x, PATCH, stride=PATCH).transpose(1, 2).reshape(-1, 3 * PATCH * PATCH)

    @torch.inference_mode()
    def prefill(self, patches):
        """Returns a state that holds the KV cache. state["prefix"] is the number of tokens processed."""
        x = torch.cat([patches @ self.patch, self.embed[:TEXT]])
        _, cache = self._run(x, None, True)
        return {"cache": cache, "token": 0, "prefix": len(x)}

    @torch.inference_mode()
    def decode_token(self, state) -> int:
        """One serial forward pass. Produces ONE action token (one dimension of one action)."""
        y, state["cache"] = self._run(self.embed[state["token"]][None], state["cache"], True)
        state["token"] = int((y[-1] @ self.embed.T).argmax())
        return state["token"]

    @torch.inference_mode()
    def head(self, state, chunk: int):
        """HEAD_STEPS passes over all `chunk` actions together. Returns a (chunk, 7) tensor."""
        a = torch.randn(chunk, ACTION_DIMS, generator=self.rng)
        for _ in range(HEAD_STEPS):
            y, _ = self._run(a @ self.action_in, state["cache"], False)
            a = a + (y @ self.action_out) / HEAD_STEPS
        return a
