"""Reference: DER, its components, and JER on exact timelines (Lesson 7.7)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

SEMANTICS = ("pyannote", "md-eval")


def no_score_zones(ref, collar, semantics):
    if semantics not in SEMANTICS:
        raise ValueError(semantics)
    side = collar / 2 if semantics == "pyannote" else collar
    zones = []
    for t in sorted(t for a, b, _ in ref for t in (a, b)) if side else ():
        if zones and t - side <= zones[-1][1]:
            zones[-1] = (zones[-1][0], t + side)
        else:
            zones.append((t - side, t + side))
    return zones


def _inside(middle, regions):
    out = np.zeros(len(middle), bool)
    for a, b in regions:
        out |= (a < middle) & (middle < b)
    return out


def _active(middle, segs):
    names = sorted({s[2] for s in segs})
    columns = [_inside(middle, [(a, b) for a, b, n in segs if n == name]) for name in names]
    return (np.stack(columns, axis=1) if names else np.zeros((len(middle), 0), bool)), names


def timeline(ref, hyp, uem, collar=0.0, semantics="pyannote", skip_overlap=False):
    zones = no_score_zones(ref, collar, semantics)
    cuts = np.unique([t for s in (*ref, *hyp, *uem, *zones) for t in s[:2]])
    middle, lengths = (cuts[1:] + cuts[:-1]) / 2, np.diff(cuts)
    r, ref_names = _active(middle, ref)
    h, hyp_names = _active(middle, hyp)
    keep = _inside(middle, uem) & ~_inside(middle, zones)
    if skip_overlap:
        keep &= r.sum(1) < 2
    return lengths[keep], r[keep], h[keep], ref_names, hyp_names


def _match(d, r, h, ref_names, hyp_names):
    shared = (h * d[:, None]).T @ r
    return {hyp_names[i]: ref_names[j] for i, j in zip(*linear_sum_assignment(-shared)) if shared[i, j] > 0}


def best_mapping(ref, hyp, uem, **options):
    return _match(*timeline(ref, hyp, uem, **options))


def score(ref, hyp, uem, mapping=None, **options):
    d, r, h, ref_names, hyp_names = timeline(ref, hyp, uem, **options)
    if mapping is None:
        mapping = _match(d, r, h, ref_names, hyp_names)
    n_ref, n_hyp, correct = r.sum(1), h.sum(1), np.zeros(len(d))
    for a, b in mapping.items():
        if a in hyp_names and b in ref_names:
            correct += h[:, hyp_names.index(a)] & r[:, ref_names.index(b)]
    out = {"miss": float(d @ np.maximum(0, n_ref - n_hyp)), "fa": float(d @ np.maximum(0, n_hyp - n_ref)),
           "confusion": float(d @ (np.minimum(n_ref, n_hyp) - correct)), "total": float(d @ n_ref)}
    errors = out["miss"] + out["fa"] + out["confusion"]
    return {**out, "der": errors / out["total"] if out["total"] else float("nan")}


def jer(ref, hyp, uem):
    d, r, h, ref_names, hyp_names = timeline(ref, hyp, uem)
    owner = {b: a for a, b in _match(d, r, h, ref_names, hyp_names).items()}
    errors = []
    for j, name in enumerate(ref_names):
        if d @ r[:, j] == 0:
            continue
        s = h[:, hyp_names.index(owner[name])] if name in owner else np.zeros(len(d), bool)
        errors.append(d @ (r[:, j] ^ s) / (d @ (r[:, j] | s)))
    return float(np.mean(errors)) if errors else float("nan")
