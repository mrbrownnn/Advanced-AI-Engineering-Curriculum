"""Provided for LAB D. A simulated hybrid diarization pipeline with two "versions".

Stages: chunk segmentation -> speaker count -> embeddings -> clustering -> reconstruction.
There is no audio and no network. The segmentation stage corrupts the reference inside each
chunk, and the embedding stage averages noisy per-frame vectors. Your pipeline.py does the
chunk grid, the overlap-add, and the reconstruction.

The version settings below are invented. They are not measurements of any pyannote release.
V2 is assumed to have better segmentation and better embeddings than V1. Each version's
clustering threshold (and V2's fa) was chosen by DER on 12 development meetings, seeds 100-102,
which no experiment uses. V2's DER was flat for thresholds 0.4-0.8.
Frames are 0.1 s. A segment list is [(start seconds, end seconds, speaker name)].
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from diarkit import vbx

FRAME, DIM, LOCAL = 0.1, 24, 3      # seconds, embedding size, speaker slots per chunk


@dataclass(frozen=True)
class Version:
    chunk: float = 10.0             # seconds
    step: float = 0.1               # fraction of the chunk
    # segmentation
    lag: float = 0.2                # every turn end is reported this much too late, seconds
    jitter: float = 0.2             # sd of the boundary error, drawn again in every chunk, seconds
    hears_second: float = 0.5       # chance that an overlapped region keeps its second speaker
    # embedding
    noise: float = 1.1              # per-frame noise relative to the speaker vectors
    exclude_overlap: bool = False
    # clustering
    method: str = "ahc"
    threshold: float = 0.8          # stop distance of centroid AHC on unit vectors
    min_size: int = 12              # AHC only: smaller clusters join the nearest large one
    fa: float = 0.07                # VBx only (Lesson 7.4)
    fb: float = 0.8


V1 = Version()
V2 = Version(lag=0.0, jitter=0.15, hears_second=0.8, noise=0.9, method="vbx", threshold=0.6)
COMPONENTS = {"segmentation": ("lag", "jitter", "hears_second"), "embedding": ("noise", "exclude_overlap"),
              "clustering": ("method", "threshold", "min_size", "fa", "fb")}


def swap(base: Version, other: Version, component: str) -> Version:
    """`base` with one component taken from `other`."""
    return replace(base, **{f: getattr(other, f) for f in COMPONENTS[component]})


def meeting(seed, speakers: int, seconds: float = 300.0):
    """Reference segments. The last speaker is quiet: few and short turns."""
    rng = np.random.default_rng((seed, speakers))
    weight = np.r_[np.ones(speakers - 1), 0.25]
    out, at, last = [], 0.5, -1
    while at < seconds - 1:
        p = weight * (np.arange(speakers) != last)
        last = int(rng.choice(speakers, p=p / p.sum()))
        length = rng.uniform(0.6, 2.0) if last == speakers - 1 or rng.random() < 0.3 else rng.uniform(2, 9)
        end = min(at + length, seconds)
        out.append((round(at, 1), round(end, 1), f"spk{last}"))
        at = max(end + (rng.uniform(-1.2, 0) if rng.random() < 0.35 else rng.uniform(0.1, 0.9)), out[-1][0] + 0.3)
    return [s for s in out if s[1] > s[0]]


def to_grid(segs, names, frames: int):
    """Bool [frames, names]."""
    y = np.zeros((frames, len(names)), bool)
    for a, b, name in segs:
        y[max(0, round(a / FRAME)): max(0, round(b / FRAME)), names.index(name)] = True
    return y


def to_segments(activity):
    """Bool [frames, clusters] -> segment list with names "0", "1", ..."""
    out = []
    for k, column in enumerate(np.asarray(activity, bool).T):
        edge = np.flatnonzero(np.diff(np.r_[False, column, False]))
        out += [(a * FRAME, b * FRAME, str(k)) for a, b in zip(edge[::2], edge[1::2])]
    return sorted(out)


def _segment(ref, v: Version, seconds, starts, seed):
    """[chunks, chunk frames, LOCAL] activity with arbitrary slot order, plus who is in each slot."""
    names = sorted({s[2] for s in ref})
    size, total = round(v.chunk / FRAME), round(seconds / FRAME)
    drop = np.random.default_rng((seed, 1)).random(len(ref))            # the same choice in every chunk
    out, who = np.zeros((len(starts), size, LOCAL), bool), np.full((len(starts), LOCAL), -1)
    for c, start in enumerate(starts):
        rng = np.random.default_rng((seed, 2, c))
        shift = v.jitter * rng.normal(size=(len(ref), 2))
        heard = []
        for i, (a, b, name) in enumerate(ref):
            if drop[i] >= v.hears_second and i and ref[i - 1][1] > a:    # starts inside another turn
                a = min(b, ref[i - 1][1])
            heard.append((a + shift[i, 0], b + v.lag + shift[i, 1], name))
        y = to_grid(heard, names, total)[start: start + size]
        talk = y.sum(0)
        keep = [k for k in np.argsort(-talk, kind="stable")[:LOCAL] if talk[k]]
        for slot, k in zip(rng.permutation(LOCAL), keep):
            out[c, : len(y), slot], who[c, slot] = y[:, k], k
    return out, who, names


def run(ref, v: Version, seconds: float, seed: int, hook=lambda name, value, ms: None, n_speakers: int | None = None):
    """Run every stage and return the hypothesis as a segment list.

    hook(stage name, array, milliseconds) is called after every stage.
    """
    from pipeline import chunk_starts, overlap_add, reconstruct, speaker_count

    def timed(name, fn):
        t = time.perf_counter()
        value = fn()
        hook(name, value[0] if isinstance(value, tuple) else value, 1e3 * (time.perf_counter() - t))
        return value

    total = round(seconds / FRAME)
    starts = chunk_starts(total, round(v.chunk / FRAME), round(v.step * v.chunk / FRAME))
    local, who, names = timed("segmentation", lambda: _segment(ref, v, seconds, starts, seed))
    count = timed("speaker_counting", lambda: speaker_count(local, starts, total))

    voices = np.random.default_rng((seed, 3)).normal(size=(len(names), DIM))
    hiss = np.random.default_rng((seed, 4)).normal(size=(total, DIM))   # overlapping chunks hear the same noise
    truth = to_grid(ref, names, total)
    clean_sum = truth.astype(float) @ voices / np.maximum(truth.sum(1), 1)[:, None]

    def embed():
        rows, where, frames = [], [], []
        for c, s in zip(*np.nonzero(local.any(1))):
            use = local[c, :, s]
            alone = use & (local[c].sum(1) == 1)
            if v.exclude_overlap and alone.sum() >= 5:
                use = alone
            at = starts[c] + np.flatnonzero(use)
            rows.append(clean_sum[at].mean(0) + 3 * v.noise * hiss[at].mean(0))
            where.append((c, s))
            frames.append(len(at))
        return np.array(rows), np.array(where), np.array(frames)

    raw, where, frames = timed("embeddings", embed)

    def cluster():
        x = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        tree = linkage(x, "centroid")
        if n_speakers:
            return fcluster(tree, n_speakers, "maxclust") - 1
        labels = fcluster(tree, v.threshold, "distance") - 1
        if v.method == "vbx":
            sd = 3 * v.noise / np.sqrt(np.median(frames))
            labels = vbx(labels, raw / sd, np.full(DIM, 1 / sd**2), fa=v.fa, fb=v.fb)
        else:
            size = np.bincount(labels)
            big = np.flatnonzero(size >= min(v.min_size, size.max()))
            centres = np.stack([x[labels == k].mean(0) for k in big])
            nearest = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(1)
            labels = np.where(np.isin(labels, big), np.searchsorted(big, labels), nearest)
        return labels

    labels = timed("clustering", cluster)
    chunk_scores = np.zeros((*local.shape[:2], labels.max() + 1))
    for (c, s), k in zip(where, labels):
        chunk_scores[c, :, k] = np.maximum(chunk_scores[c, :, k], local[c, :, s])
    activity = timed("reconstruction", lambda: reconstruct(overlap_add(chunk_scores, starts, total), count))
    return to_segments(activity)
