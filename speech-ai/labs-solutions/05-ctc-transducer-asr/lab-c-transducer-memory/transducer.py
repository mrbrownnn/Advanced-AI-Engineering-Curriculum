"""Transducer lattice, dense, tiled and pruned (Lesson 5.4)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

NEG = -1e30


def n_alignments(t: int, u: int) -> int:
    return math.comb(t + u - 1, u)


def joint_bytes(batch: int, t: int, positions: int, classes: int, bytes_per_value: int = 4) -> int:
    return batch * t * positions * classes * bytes_per_value


def batch_joint_bytes(lengths, classes: int, bytes_per_value: int = 4) -> int:
    t, u = max(a for a, _ in lengths), max(b for _, b in lengths)
    return joint_bytes(len(lengths), t, u + 1, classes, bytes_per_value)


def pick(logits, next_token, blank: int):
    lp = logits.log_softmax(-1)
    # clone: a view of one class would keep the whole V-wide tensor alive.
    return lp[..., blank].clone(), lp.gather(-1, next_token[..., None])[..., 0]


def _next_token(targets):
    return torch.cat([targets, torch.zeros_like(targets[:, :1])], 1)


def dense_lattice(joiner, enc, pred, targets, blank: int):
    b, t, p = enc.shape[0], enc.shape[1], pred.shape[1]
    blank_lp, token_lp = pick(joiner(enc[:, :, None], pred[:, None]), _next_token(targets)[:, None].expand(b, t, p), blank)
    return blank_lp, token_lp[..., :-1]


def tiled_lattice(joiner, enc, pred, targets, blank: int, frames_per_tile: int):
    parts = [checkpoint(dense_lattice, joiner, tile, pred, targets, blank, use_reentrant=False)
             for tile in enc.split(frames_per_tile, 1)]
    return torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1)


def lattice_loss(blank_lp, token_lp, t_lens, u_lens):
    b, t, p = blank_lp.shape
    n = torch.arange(t + p - 1, device=blank_lp.device)[:, None] - torch.arange(p, device=blank_lp.device)[None]
    inside = (n >= 0) & (n < t)
    index = n.clamp(0, t - 1)[None].expand(b, -1, -1)
    blank_d = blank_lp.gather(1, index).masked_fill(~inside, NEG)          # [b, diagonal, u]
    token_d = token_lp.gather(1, index[..., :-1]).masked_fill(~inside[:, :-1], NEG)
    alpha = torch.full((b, p), NEG, dtype=blank_lp.dtype)
    alpha[:, 0] = 0
    out = [alpha]
    for d in range(t + p - 2):
        stay = alpha + blank_d[:, d]
        up = torch.cat([torch.full((b, 1), NEG, dtype=alpha.dtype), alpha[:, :-1] + token_d[:, d]], 1)
        alpha = torch.logaddexp(stay, up)
        out.append(alpha)
    row = torch.arange(b)
    last = t_lens - 1 + u_lens
    total = torch.stack(out, 1)[row, last, u_lens] + blank_d[row, last, u_lens]
    return torch.where(total < NEG / 1e6, torch.full_like(total, math.inf), -total)


def simple_lattice(am, lm, targets, blank: int):
    a, m = am.amax(-1, keepdim=True), lm.amax(-1, keepdim=True)
    norm = a + m.transpose(1, 2) + torch.log((am - a).exp() @ (lm - m).exp().transpose(1, 2))
    blank_lp = am[..., blank, None] + lm[..., blank][:, None] - norm
    b, t, u = am.shape[0], am.shape[1], targets.shape[1]
    am_y = am.gather(2, targets[:, None].expand(b, t, u))
    lm_y = lm[:, :-1].gather(2, targets[..., None])[..., 0]
    return blank_lp, am_y + lm_y[:, None] - norm[..., :-1]


def prune_starts(occupancy, s_range: int) -> np.ndarray:
    occ = np.asarray(occupancy, dtype=float)
    t, p = occ.shape
    if s_range >= p:
        return np.zeros(t, dtype=int)
    step, last = s_range - 1, p - s_range
    if (t - 1) * step < last:
        raise ValueError(f"no path: {t} frames, {p - 1} tokens, s_range {s_range}")
    total = np.concatenate([np.zeros((t, 1)), np.cumsum(occ, 1)], 1)
    starts = np.argmax(total[:, s_range:] - total[:, :-s_range], axis=1)
    starts = np.maximum.accumulate(np.minimum(starts, np.arange(t) * step))
    starts[-1] = last
    for i in range(t - 2, -1, -1):
        starts[i] = max(starts[i], starts[i + 1] - step)
    return starts


def pruned_lattice(joiner, enc, pred, targets, starts, s_range: int, blank: int):
    b, t, p = enc.shape[0], enc.shape[1], pred.shape[1]
    s = min(s_range, p)
    index = starts[..., None] + torch.arange(s)
    rows = torch.arange(b)[:, None, None]
    blank_w, token_w = pick(joiner(enc[:, :, None], pred[rows, index]), _next_token(targets)[rows, index], blank)
    empty = torch.full((b, t, p), NEG, dtype=blank_w.dtype)
    return empty.scatter(2, index, blank_w), empty.scatter(2, index, token_w)[..., :-1]
