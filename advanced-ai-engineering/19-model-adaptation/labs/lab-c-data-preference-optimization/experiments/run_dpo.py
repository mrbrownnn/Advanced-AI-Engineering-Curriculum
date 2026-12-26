"""Lab C experiment 2: DPO at three beta values, with two optimizers.

    python experiments/run_dpo.py
"""
from common import LAB, accuracy, batches, labkit, sft, tensors, toylm, w  # isort: skip
import numpy as np
import torch
from losses import dpo_loss, mean_kl, sequence_logprob

BETAS, EPOCHS, SEED = (0.03, 0.3, 3.0), 3, 0
rng = np.random.default_rng(31)
fields = list(dict.fromkeys(w.ticket_fields(rng) for _ in range(1100)))


def pairs(fs):
    """Chosen: the full record. Rejected: the same record with a wrong priority digit."""
    chosen = [(w.ticket_prompt(f), w.full_record(f)) for f in fs]
    rejected = []
    for (p, r) in chosen:
        bad = list(r)
        at = bad.index(w.KEY_PRIORITY) + 1
        bad[at] = w.DIGIT + (bad[at] - w.DIGIT + int(rng.integers(1, 10))) % 10
        rejected.append((p, bad))
    return chosen, rejected


reference = sft([(w.ticket_prompt(f), w.full_record(f)) for f in fields[:200]], epochs=5, seed=SEED)
reference.requires_grad_(False)
chosen, rejected = pairs(fields[200:800])
held_chosen, held_rejected = pairs(fields[800:1000])
prompts = [p for p, _ in held_chosen]


def logp(model, items):
    ids, mask, _ = tensors(items)
    return sequence_logprob(model(ids), ids, mask)


def kl_to_reference(model):
    """Per-token KL at positions sampled from the policy itself."""
    samples = [(p, o) for p, o in zip(prompts, toylm.generate(model, prompts, 14, temperature=1.0, seed=1))]
    ids, mask, _ = tensors(samples)
    return mean_kl(model(ids), reference(ids), mask).item()


rows = []
with torch.no_grad():
    ref_c, ref_r = logp(reference, chosen), logp(reference, rejected)
    ref_hc, ref_hr = logp(reference, held_chosen), logp(reference, held_rejected)
print(f"reference: held-out accuracy {accuracy(reference, held_chosen):.3f}")
for name, make in {"Adam": lambda p: torch.optim.Adam(p, lr=2e-4), "SGD": lambda p: torch.optim.SGD(p, lr=0.03)}.items():
    for beta in BETAS:
        model = toylm.clone(reference).requires_grad_(True)
        opt, order = make(model.parameters()), np.random.default_rng(SEED)
        for epoch in range(EPOCHS):
            for index in batches(range(len(chosen)), 32, order):
                loss = dpo_loss(logp(model, [chosen[i] for i in index]), logp(model, [rejected[i] for i in index]),
                                ref_c[index], ref_r[index], beta)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                h_w, h_l = logp(model, held_chosen) - ref_hc, logp(model, held_rejected) - ref_hr
                row = {"optimizer": name, "beta": beta, "epoch": epoch + 1, "last_train_loss": loss.item(),
                       "chosen_log_ratio": h_w.mean().item(), "rejected_log_ratio": h_l.mean().item(),
                       "margin": beta * (h_w - h_l).mean().item(), "kl_to_reference": kl_to_reference(model),
                       "held_out_accuracy": accuracy(model, held_chosen)}
            rows.append(row)
        print(f"{name:4s} beta {beta:<4g}: held-out log ratio chosen {row['chosen_log_ratio']:+7.2f} rejected "
              f"{row['rejected_log_ratio']:+7.2f}  KL to reference {row['kl_to_reference']:.4f}  accuracy {row['held_out_accuracy']:.3f}")
path = labkit.write_run(LAB, "dpo", rows, {
    "question": "Does a lower beta move the policy further from the reference?",
    "workload": {"configuration": f"{len(chosen)} pairs, {EPOCHS} epochs, {len(prompts)} held-out prompts, one seed"},
    "aggregated_metrics": {"final": [r for r in rows if r["epoch"] == EPOCHS]},
    "known_limitations": ["one training seed", "KL is per token, at sampled positions", "toy model; learning rates not tuned per beta"]})
print(f"wrote {len(rows)} rows to {path}")
