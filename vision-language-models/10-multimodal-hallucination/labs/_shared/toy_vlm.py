"""A tiny vision-language model: 32 image tokens, then text, in one small causal transformer.

The image encoder turns each 8 x 8 cell into two tokens that both see the whole cell, so the
image tokens are redundant, as the outputs of a real vision encoder are.

Plumbing, not an exercise. Checkpoints are made by make_checkpoints.py. It is a toy: nothing
measured on it is a result about CLIP, LLaVA or any other real model.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import toy_world as W

torch.set_num_threads(1)
HERE = pathlib.Path(__file__).resolve().parent
TOKENS_PER_CELL, N_IMAGE_TOKENS, MAX_TEXT = 2, 32, 96


class Cache:
    """Keys and values per layer. forward() APPENDS to the cache it is given, in place."""

    def __init__(self, layers: int):
        self.k, self.v = [None] * layers, [None] * layers

    def __len__(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def append(self, layer, k, v):
        if self.k[layer] is not None:
            k, v = torch.cat([self.k[layer], k], 2), torch.cat([self.v[layer], v], 2)
        self.k[layer], self.v[layer] = k, v
        return k, v

    def repeat(self, n: int) -> "Cache":
        """A new cache with every row repeated n times: n questions about the same image."""
        new = Cache(len(self.k))
        new.k = [k.repeat_interleave(n, 0) for k in self.k]
        new.v = [v.repeat_interleave(n, 0) for v in self.v]
        return new


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, cache, layer):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = cache.append(layer, k, v)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.n2(x))


class ToyVLM(nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads)
        self.encoder = nn.Sequential(nn.Linear(W.CELL * W.CELL * 3, 4 * d), nn.GELU(), nn.Linear(4 * d, TOKENS_PER_CELL * d))
        self.img_pos = nn.Parameter(torch.randn(N_IMAGE_TOKENS, d) * 0.02)
        self.tok = nn.Embedding(len(W.VOCAB), d)
        self.txt_pos = nn.Parameter(torch.randn(MAX_TEXT, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.tok.weight, std=0.05)

    def image_embeddings(self, images, keep=None):
        """images (B, 32, 32, 3) -> (B, n, d). keep: (B, n) indices of the image tokens that stay."""
        x = torch.as_tensor(images)
        b, g, c = len(x), W.GRID, W.CELL
        x = x.view(b, g, c, g, c, 3).permute(0, 1, 3, 2, 4, 5).reshape(b, g * g, -1)
        x = self.encoder(x).view(b, N_IMAGE_TOKENS, -1) + self.img_pos
        if keep is not None:
            x = x[torch.arange(b)[:, None], torch.as_tensor(keep)]
        return x

    def forward(self, tokens=None, images=None, cache=None, keep=None, text_start: int = 0):
        """Logits of the text positions. The image block sees itself fully; text is causal.

        text_start: position of tokens[:, 0] in the text. With a cache, new keys and values are appended to it.
        """
        parts = []
        if images is not None:
            parts.append(self.image_embeddings(images, keep))
        n_img = parts[0].shape[1] if parts else 0
        if tokens is not None:
            t = torch.as_tensor(tokens)
            parts.append(self.tok(t) + self.txt_pos[text_start:text_start + t.shape[1]])
        x = torch.cat(parts, 1)
        past, n = (0 if cache is None else len(cache)), x.shape[1]
        mask = torch.ones(n, past + n, dtype=torch.bool).tril(past)
        mask[:n_img, :past + n_img] = True
        for i, block in enumerate(self.blocks):
            x = block(x, mask, cache, i)
        return self.norm(x[:, n_img:]) @ self.tok.weight.T

    def new_cache(self) -> Cache:
        return Cache(len(self.blocks))


def save(model: ToyVLM, path):
    np.savez_compressed(path, **{k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()},
                        **{f"config.{k}": v for k, v in model.config.items()})


def load(name: str = "base") -> ToyVLM:
    """Checkpoint _shared/checkpoints/<name>.npz."""
    with np.load(HERE / "checkpoints" / f"{name}.npz") as z:
        model = ToyVLM(**{k[7:]: int(z[k]) for k in z.files if k.startswith("config.")})
        model.load_state_dict({k: torch.tensor(z[k].astype(np.float32)) for k in z.files if not k.startswith("config.")})
    return model.eval().requires_grad_(False)


@torch.no_grad()
def generate(model, prompts, images=None, per_image: int = 1, max_new: int = 48, keep=None,
             sample_seed: int | None = None, process=None) -> list[str]:
    """Decode one batch of equally long prompts; greedy unless sample_seed is given. Returns texts.

    images: (B, 32, 32, 3) with len(prompts) == B * per_image, or None for text only.
    process: optional function on the (rows, vocabulary) next-token logits of each step.
    """
    cache = model.new_cache()
    if images is not None:
        model(images=images, cache=cache, keep=keep)
        if per_image > 1:
            cache = cache.repeat(per_image)
    gen = None if sample_seed is None else torch.Generator().manual_seed(sample_seed)
    tokens, start, out = torch.tensor(prompts), 0, []
    done = torch.zeros(len(tokens), dtype=torch.bool)
    for _ in range(max_new):
        logits = model(tokens, cache=cache, text_start=start)[:, -1]
        start += tokens.shape[1]
        if process is not None:
            logits = process(logits)
        nxt = logits.argmax(-1) if gen is None else torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0]
        nxt[done] = W.PAD
        out.append(nxt)
        done |= nxt == W.EOS
        if done.all():
            break
        tokens = nxt[:, None]
    rows = torch.stack(out, 1).tolist()
    return [W.decode([t for t in r if t != W.PAD]) for r in rows]
