"""Lab A experiment 3: can factored layers follow objects that move? Tiny trained models.

Each token may hold one object: a random key plus, in frame 0 only, a payload. The model
must write each object's payload at its position in the last frame. All models have two
attention layers and the same number of weights. Only the axes differ.

    python experiments/run_motion.py
"""
import pathlib
import sys

import torch
from torch import nn

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from attention import full_attention, spatial_attention, temporal_attention  # noqa: E402

torch.set_num_threads(1)
T, S, OBJECTS, KEY, PAY, WIDTH = 2, 8, 6, 8, 2, 32
STEPS, BATCH, SEEDS = 300, 32, (0, 1)
PATTERNS = {"full, full": (full_attention, full_attention),
            "space, time": (spatial_attention, temporal_attention),
            "time, space": (temporal_attention, spatial_attention)}


def batch(motion, g):
    """x (B, T, S, KEY+PAY), target (B, S, PAY), occupied (B, S) in the last frame."""
    place = torch.rand(BATCH, S, generator=g).argsort(-1)[:, :OBJECTS]
    key = nn.functional.normalize(torch.randn(BATCH, OBJECTS, KEY, generator=g), dim=-1) * KEY ** 0.5
    pay = torch.randint(0, 2, (BATCH, OBJECTS, PAY), generator=g) * 2.0 - 1
    x, b = torch.zeros(BATCH, T, S, KEY + PAY), torch.arange(BATCH)[:, None]
    for t in range(T):
        if t and motion == "same shift":
            place = (place + 2) % S
        elif t and motion == "independent":
            place = torch.rand(BATCH, S, generator=g).argsort(-1)[:, :OBJECTS]
        x[b, t, place] = torch.cat([key, pay if t == 0 else torch.zeros_like(pay)], -1)
    target, occupied = torch.zeros(BATCH, S, PAY), torch.zeros(BATCH, S, dtype=torch.bool)
    target[b, place], occupied[b, place] = pay, True
    return x, target, occupied


class Net(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers
        self.inp, self.out = nn.Linear(KEY + PAY, WIDTH), nn.Linear(WIDTH, PAY)
        self.time, self.space = (nn.Parameter(torch.randn(*n, WIDTH) * 0.3) for n in ((T, 1), (1, S)))
        self.qkv = nn.ModuleList(nn.Linear(WIDTH, 3 * WIDTH) for _ in layers)
        self.mlp = nn.ModuleList(nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(),
                                               nn.Linear(WIDTH, WIDTH)) for _ in layers)
        self.norm = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in layers)

    def forward(self, x):
        h = self.inp(x) + self.time + self.space
        for attend, qkv, mlp, norm in zip(self.layers, self.qkv, self.mlp, self.norm):
            h = h + attend(*qkv(norm(h)).chunk(3, -1))
            h = h + mlp(h)
        return self.out(h[:, -1])


rows, summary = [], {}
for motion in ("still", "same shift", "independent"):
    for name, layers in PATTERNS.items():
        for seed in SEEDS:
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(100 + seed)
            net = Net(layers)
            opt = torch.optim.Adam(net.parameters(), 3e-3)
            for _ in range(STEPS):
                x, y, on = batch(motion, g)
                loss = (net(x) - y)[on].square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                held = torch.Generator().manual_seed(999)
                error = sum(((net(x)[on] > 0) != (y[on] > 0)).float().mean().item()
                            for x, y, on in (batch(motion, held) for _ in range(32))) / 32
            rows.append({"motion": motion, "pattern": name, "seed": seed, "payload_bit_error": error,
                         "final_train_loss": loss.item()})
        errors = [r["payload_bit_error"] for r in rows[-len(SEEDS):]]
        summary[f"{motion} / {name}"] = errors
        print(f"{motion:12s} {name:12s} payload bit error {errors}  (guessing is 0.5)")
path = labkit.write_run(LAB, "motion", rows, {
    "question": "Which axis orders let two attention layers copy a payload along a moving object?",
    "workload": {"configuration": f"T={T}, S={S}, {OBJECTS} objects, width {WIDTH}, {STEPS} steps, seeds {SEEDS}"},
    "aggregated_metrics": {"payload_bit_error": summary},
    "known_limitations": ["a synthetic matching task, not video quality", "two layers, one head, two seeds"]})
print(f"wrote {len(rows)} rows to {path}")
