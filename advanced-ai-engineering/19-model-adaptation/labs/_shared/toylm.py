"""Provided plumbing for Module 19: a tiny decoder that really trains on a CPU.

About 100,000 parameters, two layers, seven linear projections per layer with the usual
names (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj). Token sequences are
right-padded; attention is causal, so padding never changes earlier positions.
"""
from __future__ import annotations

import copy
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

torch.set_num_threads(1)

PAD, BOS, EOS, USER, ASST = 0, 1, 2, 3, 4
VOCAB, MAX_LEN = 124, 64
BASE_FILE = pathlib.Path(__file__).with_name("base_model.npz")
ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Block(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(d, d, bias=False))
        self.gate_proj, self.up_proj = nn.Linear(d, ffn, bias=False), nn.Linear(d, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = (f(h).view(b, t, self.heads, -1).transpose(1, 2) for f in (self.q_proj, self.k_proj, self.v_proj))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(b, t, d))
        h = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class TinyLM(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, ffn=128, vocab=VOCAB, max_len=MAX_LEN):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads, ffn) for _ in range(layers))
        self.norm, self.lm_head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.checkpointing = False

    def forward(self, ids):
        """ids [batch, time] -> logits [batch, time, vocab]. logits[:, t] predict ids[:, t + 1]."""
        x = self.tok(ids) + self.pos.weight[: ids.shape[1]]
        for block in self.blocks:
            if self.checkpointing and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.lm_head(self.norm(x))


def load_base() -> TinyLM:
    """The shipped base model (trained by make_base.py), in fp32."""
    model = TinyLM()
    with np.load(BASE_FILE) as f:
        model.load_state_dict({k: torch.from_numpy(f[k].astype(np.float32)) for k in f.files})
    return model


def clone(model):
    return copy.deepcopy(model)


def pad(seqs) -> torch.Tensor:
    """Right-pad lists of token ids into one [batch, time] tensor."""
    out = torch.full((len(seqs), max(map(len, seqs))), PAD)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


@torch.no_grad()
def generate(model, prompts, max_new=16, temperature=0.0, seed=0) -> list[list[int]]:
    """Continue each prompt. temperature 0 is greedy. The result includes EOS if it was emitted."""
    rng = torch.Generator().manual_seed(seed)
    n, lens = len(prompts), torch.tensor([len(p) for p in prompts])
    ids = F.pad(pad(prompts), (0, max_new), value=PAD)
    rows, done, out = torch.arange(n), torch.zeros(n, dtype=torch.bool), [[] for _ in range(n)]
    for step in range(max_new):
        logits = model(ids[:, : int(lens.max()) + step])[rows, lens + step - 1]
        if temperature > 0:
            token = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=rng)[:, 0]
        else:
            token = logits.argmax(-1)
        token[done] = PAD
        ids[rows, lens + step] = token
        for i in torch.nonzero(~done)[:, 0].tolist():
            out[i].append(int(token[i]))
        done |= token == EOS
        if done.all():
            break
    return out


def fit(model, examples, *, epochs=1, lr=1e-3, batch=32, seed=0) -> int:
    """Plain SFT on (prompt, response) pairs; only response tokens carry loss.

    Updates the parameters that require gradients. The seed sets the data order. Returns
    the number of tokens processed, which the cost accounting uses.
    """
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    tokens = 0
    for _ in range(epochs):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), batch):
            chosen = [examples[i] for i in order[start:start + batch]]
            ids = pad([p + r for p, r in chosen])
            target = torch.full_like(ids, -100)
            for i, (p, r) in enumerate(chosen):
                target[i, len(p):len(p) + len(r)] = ids[i, len(p):len(p) + len(r)]
                tokens += len(p) + len(r)
            loss = F.cross_entropy(model(ids)[:, :-1].flatten(0, 1), target[:, 1:].flatten(), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return tokens
