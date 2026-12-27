"""Lab C experiment 2: train the same tiny transducer with several s_range values, then swap blanks.

Synthetic token features; "WER" is the token error rate of the toy. Takes 10-20 s.

    python experiments/run_prune_training.py
    python experiments/run_prune_training.py --seed 1
    python experiments/run_prune_training.py --stack 3    # fewer frames for the same tokens
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from metrics import error_rates, wer_interval  # noqa: E402
from rnnt_model import DIM, TinyTransducer, collate, greedy_decode, tokens_dataset  # noqa: E402
from transducer import dense_lattice, lattice_loss, prune_starts, pruned_lattice, simple_lattice  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--stack", type=int, default=1, help="join this many feature frames into one: a lower frame rate")
args = ap.parse_args()
N_TOKENS, BATCH = 24, 16


def data(n, seed, blank):
    """Token data with every `--stack` feature frames joined into one wider frame."""
    k = args.stack
    out = []
    for x, y in tokens_dataset(n, seed, N_TOKENS, blank):
        x = np.pad(x, ((0, -len(x) % k), (0, 0)))
        out.append((x.reshape(len(x) // k, -1), y))
    return out


train = {b: data(800, 1, b) for b in (0, N_TOKENS)}
dev = {b: data(100, 2, b) for b in (0, N_TOKENS)}


def losses(m, items, s_range, blank):
    """(simple loss, main loss, share of the simple loss's occupancy that the windows keep)."""
    x, y, t, u = collate(items)
    enc, pred = m.encode(x), m.predict(y, blank)
    bl, tl = simple_lattice(m.simple_am(enc), m.simple_lm(pred), y, blank)
    simple = lattice_loss(bl, tl, t, u)
    if s_range is None:
        return simple, lattice_loss(*dense_lattice(m.joiner, enc, pred, y, blank), t, u), 1.0
    g_blank, g_token = torch.autograd.grad(simple.sum(), (bl, tl), retain_graph=True)
    occ = -g_blank.clone()
    occ[..., :-1] -= g_token
    starts = torch.zeros(len(items), x.shape[1], dtype=torch.long)
    kept = 0.0
    for i, (ti, ui) in enumerate(zip(t.tolist(), u.tolist())):
        o = occ[i, :ti, :ui + 1].numpy()
        s = prune_starts(o, s_range)
        starts[i, :ti] = torch.tensor(s)
        starts[i, ti:] = int(s[-1])
        kept += sum(o[k, a:a + s_range].sum() for k, a in enumerate(s)) / o.sum() / len(items)
    return simple, lattice_loss(*pruned_lattice(m.joiner, enc, pred, y, starts, s_range, blank), t, u), kept


def fit(s_range, blank=0):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    m = TinyTransducer(N_TOKENS + 1, dim=DIM * args.stack)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    kept = []
    for _ in range(args.steps):
        items = [train[blank][i] for i in rng.integers(0, len(train[blank]), BATCH)]
        simple, main, k = losses(m, items, s_range, blank)
        loss = (0.5 * simple + main).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        kept.append(k)
    return m, kept


rows, table, models = [], {}, {}
for s in (1, 2, 3, 5, None):
    name = f"s_range {s}" if s else "dense"
    try:
        m, kept = fit(s)
    except ValueError as e:
        print(f"{name:10s} ValueError: {e}")
        table[name] = {"error": str(e)}
        continue
    models[name] = m
    pairs = [(y, greedy_decode(m, x, 0)) for x, y in dev[0]]
    with torch.no_grad():
        dense = float(losses(m, dev[0], None, 0)[1].mean())
    with torch.enable_grad():
        own = float(losses(m, dev[0], s, 0)[1].mean().detach())
    rows += [{"system": name, "ref": r, "hyp": h} for r, h in pairs]
    table[name] = r = {**error_rates(pairs), "ci95": wer_interval(pairs), "dev_loss_own": own, "dev_loss_dense": dense,
                       "occupancy_kept_first_20": float(np.mean(kept[:20])), "occupancy_kept_last_20": float(np.mean(kept[-20:]))}
    print(f"{name:10s} TER {r['wer']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  dev loss, own window {own:.3f}, dense {dense:.3f}  "
          f"occupancy kept, first / last 20 steps {r['occupancy_kept_first_20']:.3f} / {r['occupancy_kept_last_20']:.3f}")

# BREAK: a model trained with blank as the last class, decoded with both conventions.
m, _ = fit(5, blank=N_TOKENS)
swap = {}
for name, blank in (("last class (as trained)", N_TOKENS), ("index 0", 0)):
    pairs = [(y, greedy_decode(m, x, blank)) for x, y in dev[N_TOKENS]]
    ratio = sum(len(h) for _, h in pairs) / sum(len(r) for r, _ in pairs)
    swap[name] = {**error_rates(pairs), "output_over_reference_length": ratio}
    print(f"trained with blank last, decoder blank = {name:24s} TER {swap[name]['wer']:.2f}, output length / reference {ratio:.2f}")
print("wrote", labkit.write_run(LAB, "prune-training", rows, {
    "question": "How small may s_range be before accuracy falls?",
    "workload": {"configuration": f"800 synthetic utterances, {args.steps} steps of {BATCH}, seed {args.seed}, stack {args.stack}"},
    "aggregated_metrics": {"by_s_range": table, "blank_swap": swap},
    "confidence": {"method": "bootstrap over dev utterances", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["one training seed per run", "no warm-up of the loss scales", "toy features"]}))
