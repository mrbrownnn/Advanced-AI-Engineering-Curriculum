"""Train the Lab D toy and write toy_transducer.npz. The file is already in this folder.

Token times are known, so both heads are trained with cross-entropy on the known alignment: a token
at its onset frame, blanks elsewhere, and for TDT the distance to the next onset (at most 4).
Real systems train on the sum over alignments. Stops by itself after 15-60 seconds.

    python fixtures/make_checkpoint.py
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "_shared"))
from tdt_toy import BLANK, DIM, DURATIONS, VOCAB, Domains, dataset  # noqa: E402

torch.set_num_threads(1)
D, STEPS, BATCH = 48, 1200, 32


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(DIM, D, 5, padding=2), nn.Conv1d(D, D, 9, padding=4)

    def forward(self, x):
        h = torch.tanh(self.c1(x.transpose(1, 2)))
        return (h + torch.tanh(self.c2(h))).transpose(1, 2)


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.e1, self.e2 = nn.Embedding(VOCAB + 1, D), nn.Embedding(VOCAB + 1, D)
        self.proj, self.out = nn.Linear(D, D), nn.Linear(D, width)

    def forward(self, enc, last, prev):
        return self.out(torch.tanh(self.proj(enc) + self.e1(last) + self.e2(prev)))


def nodes(y, onsets, t_total):
    """Rows (frame, last token, token before it, target symbol, target duration) on the known path."""
    out, u, dmax = [], 0, max(DURATIONS)
    for t in range(t_total):
        while u <= len(y):
            last, prev = (y[u - 1] if u else BLANK), (y[u - 2] if u > 1 else BLANK)
            if u < len(y) and onsets[u] == t:
                after = onsets[u + 1] if u + 1 < len(y) else t_total
                out.append((t, last, prev, y[u], min(dmax, after - t)))
                u += 1
            else:
                after = onsets[u] if u < len(y) else t_total
                out.append((t, last, prev, BLANK, min(dmax, after - t)))
                break
    return out


torch.manual_seed(0)
rng = np.random.default_rng(0)
text = Domains()
train = [item for i, speed in enumerate(("dense", "normal", "sparse")) for item in dataset(1000, 100 + i, text.source, speed)]
enc, rnnt, tdt = Encoder(), Head(VOCAB + 1), Head(VOCAB + 1 + len(DURATIONS))
params = [*enc.parameters(), *rnnt.parameters(), *tdt.parameters()]
opt = torch.optim.Adam(params, lr=4e-3)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS, pct_start=0.1)
for step in range(STEPS):
    items = [train[i] for i in rng.integers(0, len(train), BATCH)]
    x = torch.zeros(BATCH, max(len(f) for _, f, _ in items), DIM)
    rows = []
    for i, (y, f, onsets) in enumerate(items):
        x[i, :len(f)] = torch.from_numpy(f)
        rows += [(i, *n) for n in nodes(y, onsets, len(f))]
    b, t, last, prev, sym, dur = torch.tensor(rows).T
    h = enc(x)[b, t]
    a, z = rnnt(h, last, prev), tdt(h, last, prev)
    loss = F.cross_entropy(a, sym) + F.cross_entropy(z[:, :VOCAB + 1], sym) + 0.5 * F.cross_entropy(z[:, VOCAB + 1:], dur)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 200 == 0 or step == STEPS - 1:
        print(step, round(float(loss.detach()), 3), flush=True)
out = {f"{name}.{k}": v.detach().numpy().astype(np.float32)
       for name, m in (("enc", enc), ("rnnt", rnnt), ("tdt", tdt)) for k, v in m.state_dict().items()}
np.savez_compressed(HERE / "toy_transducer.npz", **out)
