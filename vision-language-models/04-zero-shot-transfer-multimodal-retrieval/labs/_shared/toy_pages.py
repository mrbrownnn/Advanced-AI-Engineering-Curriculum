"""Drawn pages and a tiny late-interaction encoder. Not part of any exercise.

A page is a grid of cells, 12 wide and 8 to 14 high. A cell is blank or shows one of 240 invented glyphs,
8 x 8 pixels each. A query is a list of glyph ids ("words"). The model gives one 32-d unit vector per
cell, 6 more per page (the prompt tokens of ColPali), and one per query token.

The model has about 42k weights and has only seen these pages. Nothing here is a result about ColPali.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
WORDS, COLS, DIM, N_PROMPT = 240, 12, 32, 6
TOPICS, PER_TOPIC = 16, 40
torch.set_num_threads(1)


def _glyphs():
    """Random strokes in the inner 6 x 6 pixels, blurred over 2 x 1 blocks so that glyphs share parts."""
    rng = np.random.default_rng(12345)
    g = np.zeros((WORDS, 8, 8), np.float32)
    g[:, 1:7, 1:7] = np.repeat(rng.random((WORDS, 3, 6)) < 0.45, 2, axis=1)
    return g


GLYPHS = _glyphs()
_topic_words = np.random.default_rng(777).permuted(np.tile(np.arange(WORDS), (TOPICS, 1)), axis=1)[:, :PER_TOPIC]


def make_page(rng, fill: float) -> np.ndarray:
    """Word ids on a grid (rows, 12), -1 for a blank cell. A page mostly uses the words of one topic."""
    rows = int(rng.integers(8, 15))
    words = np.where(rng.random((rows, COLS)) < 0.7, rng.choice(_topic_words[rng.integers(TOPICS)], (rows, COLS)),
                     rng.integers(0, WORDS, (rows, COLS)))
    return np.where(rng.random((rows, COLS)) < fill, words, -1)


def make_query(rng, page, length: int) -> np.ndarray:
    """`length` different words of the page, in random order (fewer if the page has fewer)."""
    return rng.permutation(np.unique(page[page >= 0]))[:length]


def draw(page, rng, noise: float = 0.5) -> np.ndarray:
    """Pixels of every cell: (rows, 12, 64) float32, dark glyphs as 1 on 0 plus noise."""
    img = np.where((page >= 0)[..., None], GLYPHS[page].reshape(*page.shape, 64), 0)
    return (img + rng.normal(0, noise, img.shape)).astype(np.float32)


class PageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
        self.near = nn.Conv2d(64, 64, 3, padding=1, groups=64)     # every cell sees its neighbours
        self.out = nn.Linear(64, DIM)
        self.prompt = nn.Parameter(torch.randn(N_PROMPT, 64))
        self.word = nn.Embedding(WORDS, 64)
        self.aug = nn.Parameter(torch.randn(64) * 0.5)             # the augmentation token
        self.place = nn.Parameter(torch.randn(10, 64) * 0.5)       # position of an augmentation token
        self.context = nn.Linear(64, 64)
        self.q_out = nn.Linear(64, DIM)

    def pages(self, drawn):
        """list of (rows, 12, 64) -> (B, longest, 32), zero vectors as padding. Cells first, then 6 prompt vectors."""
        out = []
        for x in drawn:
            h = self.cell(torch.as_tensor(x))
            h = h + self.near(h.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
            h = h.reshape(-1, 64)
            out.append(F.normalize(self.out(torch.cat([h, self.prompt + h.mean(0)])), dim=-1))
        return nn.utils.rnn.pad_sequence(out, batch_first=True)

    def query(self, words, n_aug: int):
        """(len(words) + n_aug, 32) unit vectors. Every vector sees the mean of the query."""
        w = self.word(torch.as_tensor(np.asarray(words)))
        c = self.context(w.mean(0))
        h = torch.cat([w + 0.3 * c, self.aug + self.place[:n_aug] + c])
        return F.normalize(self.q_out(h), dim=-1)

    @torch.no_grad()
    def encode_pages(self, drawn, batch: int = 32) -> list[np.ndarray]:
        """What a batched index build stores: per page an array (L, 32), padded with zeros to its batch's longest page."""
        out = []
        for i in range(0, len(drawn), batch):
            out += list(self.pages(drawn[i:i + batch]).numpy().astype(np.float64))
        return out

    @torch.no_grad()
    def encode_queries(self, queries, n_aug: int = 10) -> list[np.ndarray]:
        return [self.query(q, n_aug).numpy().astype(np.float64) for q in queries]


def load_page_model() -> PageModel:
    model = PageModel()
    with np.load(HERE / "toy_pages.npz") as f:
        model.load_state_dict({k: torch.tensor(f[k].astype(np.float32)) for k in f.files})
    return model.eval()


def corpus(n_per_slice: int, seed: int, queries_per_page: int = 2):
    """A test set: n sparse pages (15% of the cells filled), then n dense pages (85%).

    Returns dict with drawn, grids, dense (bool per page), queries (3 to 8 words), target (page per query).
    """
    rng = np.random.default_rng(seed)
    grids = [make_page(rng, f) for f in (0.15, 0.85) for _ in range(n_per_slice)]
    target = np.repeat(np.arange(len(grids)), queries_per_page)
    return {"grids": grids, "drawn": [draw(g, rng) for g in grids], "dense": np.arange(len(grids)) >= n_per_slice,
            "queries": [make_query(rng, grids[t], int(rng.integers(3, 9))) for t in target], "target": target}
