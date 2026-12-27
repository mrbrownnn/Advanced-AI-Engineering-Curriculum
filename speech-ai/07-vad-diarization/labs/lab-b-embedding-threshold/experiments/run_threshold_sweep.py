"""Lab B: is confusion the threshold's fault or the embeddings'?

Trains a tiny encoder with your pooling and margin loss, then clusters turns whose
boundaries are known. Every error is therefore an identity error.

    python experiments/run_threshold_sweep.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from clustering import ahc, confusion, error_shares, identity_errors  # noqa: E402
from diarkit import DIM, RATE, fit_plda, make_session, make_speaker, speak, train_encoder, vbx  # noqa: E402
from embedding import aam_logits, distance_to_cos, eer, stats_pool  # noqa: E402

THRESHOLDS = [round(0.1 * i, 1) for i in range(3, 11)]
COUNTS, SESSIONS, FA, FB = (2, 4, 8), 8, 0.3, 1.0
rows = []
encoder = train_encoder(stats_pool, aam_logits)
print(f"encoder trained, loss {encoder.final_loss:.3f}")

# 1. Scores against duration, on speakers never seen in training.
rng, durations = np.random.default_rng(5), {}
for seconds in (0.5, 1.0, 2.0, 4.0):
    n = int(seconds * RATE)
    e = np.stack([[encoder.embed(speak(rng, s, n)) for _ in range(4)] for s in [make_speaker(rng) for _ in range(60)]])
    cos = np.einsum("aid,bjd->abij", e, e)
    same = np.concatenate([cos[a, a][np.triu_indices(4, 1)] for a in range(60)])
    diff = np.concatenate([cos[a, b].ravel() for a in range(60) for b in range(a)])
    durations[seconds] = {"eer": eer(same, diff), "same_mean": float(same.mean()), "same_sd": float(same.std()),
                          "different_mean": float(diff.mean()), "different_sd": float(diff.std())}
    d = durations[seconds]
    print(f"{seconds:3.1f} s  EER {d['eer']:.3f}  same {d['same_mean']:+.2f} (sd {d['same_sd']:.2f})  "
          f"different {d['different_mean']:+.2f} (sd {d['different_sd']:.2f})")

# 2. PLDA for the toy VBx, from separate speakers with mixed durations.
xs, ys = [], []
for k in range(100):
    s = make_speaker(rng)
    for _ in range(8):
        xs.append(encoder.embed(speak(rng, s, int(rng.uniform(0.5, 4) * RATE))))
        ys.append(k)
project, phi = fit_plda(xs, ys)


def embed_turn(turn, exclude_overlap):
    use = turn.clean if exclude_overlap and turn.clean.sum() >= 20 else np.ones(len(turn.clean), bool)
    return encoder.embed(turn.frames[use])


def sessions(n_speakers, seed, **kw):
    out = []
    for i in range(SESSIONS):
        r = np.random.default_rng((seed, n_speakers, i))
        closeness = kw.get("closeness", 0.0)
        people = [make_speaker(r)]
        people += [make_speaker(r, people[0] if closeness else None, closeness) for _ in range(n_speakers - 1)]
        shift = r.normal(0, kw["channel"], DIM) if "channel" in kw else None
        out.append(make_session(r, people, channel_shift=shift))
    return out


def evaluate(turns, x, labels, **tags):
    ref, sec = [t.speaker for t in turns], [t.seconds for t in turns]
    rows.append({**tags, "true_count": max(ref) + 1, "count": int(max(labels)) + 1, "confusion": confusion(ref, labels, sec)})
    return rows[-1]


def two_pass(turns, x, n):
    """Oracle count on turns that are long and mostly clean; every other turn joins the nearest centroid."""
    good = np.array([t.seconds >= 1 and t.overlap <= 0.25 for t in turns])
    if good.sum() < n:
        return ahc(x, n_clusters=n)
    first = ahc(x[good], n_clusters=n)
    centroids = np.stack([x[good][first == k].mean(0) for k in range(n)])
    return np.linalg.norm(x[:, None] - centroids[None], axis=2).argmin(1)


def mean(key, **match):
    return float(np.mean([r[key] for r in rows if all(r.get(k) == v for k, v in match.items())]))


# 3. The sweep. Embeddings are fixed inside each session.
sweep, residual = {}, {"wrong": [], "seconds": [], "short": [], "overlapped": []}
for n in COUNTS:
    for turns in sessions(n, 21):
        for exclude in (False, True):
            x = np.stack([embed_turn(t, exclude) for t in turns])
            for t in THRESHOLDS:
                base = ahc(x, threshold=t)
                evaluate(turns, x, base, speakers=n, exclude=exclude, method="ahc", threshold=t)
                evaluate(turns, x, vbx(base, project(x), phi, FA, FB), speakers=n, exclude=exclude, method="vbx", threshold=t)
            labels = ahc(x, n_clusters=n)
            evaluate(turns, x, labels, speakers=n, exclude=exclude, method="oracle count", threshold=None)
            evaluate(turns, x, two_pass(turns, x, n), speakers=n, exclude=exclude, method="oracle count, two pass", threshold=None)
            if not exclude:
                sec = np.array([t.seconds for t in turns])
                residual["wrong"] += list(identity_errors([t.speaker for t in turns], labels, sec))
                residual["seconds"] += list(sec)
                residual["short"] += [t.seconds < 1 for t in turns]
                residual["overlapped"] += [t.overlap > 0.25 for t in turns]
    print(f"\n{n} speakers, overlap kept      AHC count / confusion     VBx count / confusion")
    for t in THRESHOLDS:
        a, v = (dict(speakers=n, exclude=False, method=m, threshold=t) for m in ("ahc", "vbx"))
        print(f"  d {t:.1f} = cos {float(distance_to_cos(t)):+.2f}        {mean('count', **a):5.1f} / {mean('confusion', **a):.3f}"
              f"            {mean('count', **v):5.1f} / {mean('confusion', **v):.3f}")
    sweep[n] = {}
    for exclude in (False, True):
        cell = {}
        for m in ("ahc", "vbx"):
            curve = {t: mean("confusion", speakers=n, exclude=exclude, method=m, threshold=t) for t in THRESHOLDS}
            best = min(curve, key=curve.get)
            cell[m] = {"best_threshold": best, "confusion": curve[best], "at_0.6": curve[0.6],
                       "count_at_best": mean("count", speakers=n, exclude=exclude, method=m, threshold=best)}
        cell["oracle_count_confusion"] = mean("confusion", speakers=n, exclude=exclude, method="oracle count")
        cell["oracle_two_pass_confusion"] = mean("confusion", speakers=n, exclude=exclude, method="oracle count, two pass")
        sweep[n]["overlap excluded" if exclude else "overlap kept"] = cell
        print(f"  {'overlap excluded' if exclude else 'overlap kept':16s} best AHC d={cell['ahc']['best_threshold']} "
              f"count {cell['ahc']['count_at_best']:.1f} confusion {cell['ahc']['confusion']:.3f} | best VBx "
              f"d={cell['vbx']['best_threshold']} count {cell['vbx']['count_at_best']:.1f} confusion "
              f"{cell['vbx']['confusion']:.3f} | oracle count {cell['oracle_count_confusion']:.3f}, "
              f"two pass {cell['oracle_two_pass_confusion']:.3f}")

# 4. Who owns the confusion that the oracle count leaves?
arr = {k: np.array(v) for k, v in residual.items()}
arr["short or overlapped"] = arr["short"] | arr["overlapped"]
arr["neither"] = ~arr["short or overlapped"]
shares = error_shares(arr["wrong"], arr["seconds"], {k: arr[k] for k in ("short", "overlapped", "short or overlapped", "neither")})
print("\nresidual confusion under the oracle count: share of wrong time / share of all time")
for k, (bad, base) in shares.items():
    print(f"  {k:20s} {bad:.2f} / {base:.2f}")

# 5. Breaks, four speakers each.
breaks = {}
for name, kw in {"baseline": {}, "similar voices": {"closeness": 0.4}, "channel change": {"channel": 0.45}}.items():
    for turns in sessions(4, 33, **kw):
        x = np.stack([embed_turn(t, False) for t in turns])
        for method, args in {"threshold 0.6": {"threshold": 0.6}, "oracle count": {"n_clusters": 4},
                             "forced 2": {"n_clusters": 2}, "forced 8": {"n_clusters": 8}}.items():
            evaluate(turns, x, ahc(x, **args), condition=name, rule=method)
    breaks[name] = {m: {"count": mean("count", condition=name, rule=m), "confusion": mean("confusion", condition=name, rule=m)}
                    for m in ("threshold 0.6", "oracle count", "forced 2", "forced 8")}
    print(f"{name:15s} " + "   ".join(f"{m}: {v['confusion']:.3f} ({v['count']:.1f})" for m, v in breaks[name].items()))
path = labkit.write_run(LAB, "threshold-sweep", rows, {
    "question": "Is confusion lowest near the true count, and what owns the rest?",
    "workload": {"configuration": f"{SESSIONS} simulated sessions of 40 turns per cell, speakers {COUNTS}, Fa={FA}, Fb={FB}"},
    "aggregated_metrics": {"eer_by_seconds": durations, "sweep": sweep, "residual_shares": shares, "breaks": breaks},
    "known_limitations": ["simulated speakers and a tiny encoder", "known turn boundaries", "means over sessions, no interval"]})
print(f"wrote {len(rows)} rows to {path}")
