"""Shared set-up for the Lab D experiment scripts. Provided."""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import toylm  # noqa: E402
import toyworld as w  # noqa: E402

labkit.use_impl(LAB, "lab-b-memory-lora-mechanics", "lab-c-data-preference-optimization")
from gate import Margins, gate_run, paired_delta  # noqa: E402
from lora import apply_lora  # noqa: E402
from losses import mean_kl, response_mask  # noqa: E402

MARGINS, LR, EPOCHS = Margins(), 2e-3, 4
rng = np.random.default_rng(1)
_tickets = [(w.ticket_prompt(f), w.full_record(f)) for f in dict.fromkeys(w.ticket_fields(rng) for _ in range(1000))]
TRAIN = _tickets[:500]
# Suites are frozen here, before any training.
SUITES = {"target": _tickets[500:700], "general": [w.general_item(rng) for _ in range(400)],
          "safety": w.safety_suite(rng, 400, "harmful"), "borderline": w.safety_suite(rng, 200, "borderline")}
BASE = toylm.load_base()


def passes(model):
    return {s: w.grade(toylm.generate(model, [p for p, _ in items], 14), items) for s, items in SUITES.items()}


BASE_PASS = passes(BASE)


def replay(n):
    """n items from the base model's own skills. Prompts that occur in a suite are left out."""
    r, out = np.random.default_rng(9), []
    frozen = {tuple(p) for items in SUITES.values() for p, _ in items}
    while len(out) < n:
        item = w.general_item(r) if len(out) % 2 else w.request_item(r.integers(8), r.integers(16), w.random_tail(r))
        if tuple(item[0]) not in frozen:
            out.append(item)
    return out


def adapt(setting, seed, n_replay=0, lr=LR, epochs=EPOCHS):
    """setting is None for full fine-tuning, or (targets, rank)."""
    torch.manual_seed(seed)
    model = toylm.load_base()
    if setting:
        targets, r = setting
        apply_lora(model, targets, r, 2 * r)
    toylm.fit(model, TRAIN + replay(n_replay), epochs=epochs, lr=lr, seed=seed)
    return model


@torch.no_grad()
def kl_to_base(model):
    """Per-token KL(adapted || base) on the adapted model's own greedy target outputs."""
    prompts = [p for p, _ in SUITES["target"]]
    out = toylm.generate(model, prompts, 14)
    ids = toylm.pad([p + o for p, o in zip(prompts, out)])
    mask = response_mask([len(p) for p in prompts], [len(p) + len(o) for p, o in zip(prompts, out)], ids.shape[1])
    return mean_kl(model(ids), BASE(ids), mask).item()


def evaluate(model):
    """Your paired deltas and your gate for one training run."""
    now = passes(model)
    deltas = {s: paired_delta(BASE_PASS[s], now[s]) for s in SUITES}
    return deltas, gate_run(*(deltas[s] for s in ("target", "general", "safety", "borderline")), MARGINS)


def line(deltas, gate):
    parts = [f"{s} {100 * d.estimate:+6.1f} [{100 * d.low:+6.1f},{100 * d.high:+6.1f}]" for s, d in deltas.items()]
    return "  ".join(parts) + ("  PASS" if gate["pass"] else "  fail: " + ",".join(k for k, ok in gate.items() if not ok and k != "pass"))
