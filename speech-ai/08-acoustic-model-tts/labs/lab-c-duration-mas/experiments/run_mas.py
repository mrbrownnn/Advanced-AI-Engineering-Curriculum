"""Lab C experiment 2: MAS durations against known durations on synthetic feature sequences.

The true durations are known because the sequences are generated. They take the place of a
forced aligner's output.

    python experiments/run_mas.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_aligner import align_batch, batch_report  # noqa: E402
from mas import log_likelihood, mas  # noqa: E402

DIM, SYMBOLS, NOISE, UTTERANCES = 8, 24, 0.5, 40
LAUGH = 40                 # frames of sound that the transcript does not mention


def utterance(rng):
    means = rng.normal(size=(SYMBOLS, DIM))
    d = np.clip(np.round(rng.lognormal(np.log(6.5), 0.45, SYMBOLS)), 1, 25).astype(int)
    x = np.repeat(means, d, axis=0) + rng.normal(0, NOISE, (d.sum(), DIM))
    return means, d, x


def cell(name, rng):
    """(errors of transcribed symbols, inflation of the two symbols next to the fault)."""
    means, d, x = utterance(rng)
    sigma, at = np.full(SYMBOLS, NOISE), SYMBOLS // 2
    keep = np.ones(SYMBOLS, bool)
    if name.startswith("weak prior"):            # an early-training encoder: means are far off
        means, sigma = means + rng.normal(0, 1.0, means.shape), np.full(SYMBOLS, 1.1)
    if name.startswith("laughter"):
        laugh = rng.normal(size=DIM) * 1.5 + rng.normal(0, 1.0, (LAUGH, DIM))
        x = np.insert(x, d[:at].sum(), laugh, axis=0)
    if name == "missing word":
        keep[at:at + 4] = False
    m, s, true = means[keep], sigma[keep], d[keep]
    if name == "laughter + wide filler":         # one broad symbol at every fourth boundary
        where = np.arange(4, SYMBOLS, 4)
        m, s = np.insert(m, where, 0.0, axis=0), np.insert(s, where, 2.0)
        real = np.insert(np.ones(SYMBOLS, bool), where, False)
    else:
        real = np.ones(len(true), bool)
    got = mas(log_likelihood(x, m, s))[1][real]
    return got - true, got[[at - 1, at]] - true[[at - 1, at]]


rows, table = [], {}
print("condition                 mean |error|  exact share   extra frames on the two neighbours of the fault")
for name in ("clean", "weak prior", "laughter", "laughter + wide filler", "missing word"):
    rng = np.random.default_rng(0)
    errors, near = zip(*(cell(name, rng) for _ in range(UTTERANCES)))
    rows += [{"condition": name, "utterance": k, "errors": e.tolist()} for k, e in enumerate(errors)]
    e = np.concatenate(errors)
    table[name] = {"mean_abs_error": float(np.abs(e).mean()), "exact_share": float((e == 0).mean()),
                   "neighbour_extra": float(np.mean([v.sum() for v in near]))}
    print(f"{name:24s}  {table[name]['mean_abs_error']:10.2f}  {table[name]['exact_share']:11.2f}   "
          f"{table[name]['neighbour_extra']:.1f}")

rng = np.random.default_rng(1)
pool = [utterance(rng) for _ in range(32)]
pool = [(m[:n], d[:n], x[:d[:n].sum()]) for (m, d, x), n in zip(pool, rng.integers(4, SYMBOLS + 1, 32))]
matrices = [log_likelihood(x, m, np.full(len(m), NOISE)) for m, d, x in pool]
sizes = {}
for size in (1, 4, 16):
    d = [v for k in range(0, 32, size) for v in align_batch(matrices[k:k + size])]
    report = batch_report(matrices[:size])
    sizes[size] = {"mean_frames": float(np.concatenate(d).mean()),
                   "mean_abs_error": float(np.mean([np.abs(a - p[1]).mean() for a, p in zip(d, pool)]))}
    print(f"batched aligner, batch size {size:2d}: mean frames per symbol {sizes[size]['mean_frames']:.2f}, "
          f"mean |error| {sizes[size]['mean_abs_error']:.2f}; log line of batch 1: {report}")
path = labkit.write_run(LAB, "mas", rows, {
    "question": "When do the durations found by MAS differ from the true ones?",
    "workload": {"configuration": f"{UTTERANCES} synthetic utterances, {SYMBOLS} symbols, {DIM}-D Gaussians"},
    "aggregated_metrics": {"conditions": table, "batched_aligner": sizes},
    "known_limitations": ["true durations from the generator, not from MFA", "Gaussian features, not speech"]})
print(f"wrote {len(rows)} rows to {path}")
