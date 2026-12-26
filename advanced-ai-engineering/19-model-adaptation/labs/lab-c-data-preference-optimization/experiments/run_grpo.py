"""Lab C experiment 3: a GRPO-style run on a task that a program can check.

The policy writes some free letters and then a digit. Reward is 1 when the last token
before EOS is the right digit. The letters do not help: they are length without use.

    python experiments/run_grpo.py
"""
from common import LAB, labkit, sft, tensors, toylm, w  # isort: skip
import numpy as np
import torch
from losses import grpo_advantages, grpo_loss, mean_kl, token_logprobs

STEPS, PROMPTS, G, MAX_NEW, LR, SEEDS = 50, 8, 8, 14, 3e-4, (0, 1)
KL_WEIGHT = 0.1


def question(rng):
    a, b = int(rng.integers(10)), int(rng.integers(10))
    return w.chat([w.ADD, w.DIGIT + a, w.DIGIT + b]), w.DIGIT + (a + b) % 10


def start_policy():
    """SFT on answers with 0-6 random letters, half of them with a random digit at the end."""
    rng, data = np.random.default_rng(3), []
    for _ in range(600):
        prompt, answer = question(rng)
        if rng.random() < 0.5:
            answer = w.DIGIT + int(rng.integers(10))
        data.append((prompt, [w.LETTER + int(x) for x in rng.integers(0, w.N_LETTER, rng.integers(7))] + [answer, w.EOS]))
    return sft(data, epochs=4, seed=0)


def reward(output, answer):
    return float(len(output) >= 2 and output[-1] == w.EOS and output[-2] == answer)


base = start_policy().requires_grad_(False)
test_rng = np.random.default_rng(77)
test = [question(test_rng) for _ in range(300)]


def evaluate(model, seed):
    out = toylm.generate(model, [p for p, _ in test], MAX_NEW, temperature=1.0, seed=seed)
    ok = np.array([reward(o, a) for o, (_, a) in zip(out, test)])
    length = np.array([len(o) for o in out])
    ids, mask, _ = tensors([(p, o) for o, (p, _) in zip(out, test)])
    with torch.no_grad():
        kl = mean_kl(model(ids), base(ids), mask).item()
    return {"accuracy": ok.mean().item(), "length_correct": length[ok == 1].mean().item(),
            "length_incorrect": length[ok == 0].mean().item() if (ok == 0).any() else None,
            "n_incorrect": int((ok == 0).sum()), "kl_to_base": kl}


def show(r):
    wrong = "  n/a" if r["length_incorrect"] is None else f"{r['length_incorrect']:5.2f}"
    return (f"accuracy {r['accuracy']:.3f}  length correct {r['length_correct']:5.2f} incorrect {wrong} "
            f"(n={r['n_incorrect']})  KL to base {r['kl_to_base']:.4f}")


rows = [{"step": 0, "setting": "start", **evaluate(base, 0)}]
print("start:", show(rows[0]))
SETTINGS = {"GRPO, no KL": (True, 0.0, True), "GRPO, KL": (True, KL_WEIGHT, True),
            "sum over tokens, no KL": (False, 0.0, True), "GRPO, no KL, skip zero-variance": (True, 0.0, False)}
for label, (normalize, kl_weight, keep_flat) in SETTINGS.items():
    for seed in SEEDS:
        model = toylm.clone(base).requires_grad_(True)
        opt, rng, flat = torch.optim.Adam(model.parameters(), lr=LR), np.random.default_rng(100 + seed), []
        for step in range(1, STEPS + 1):
            asked = [question(rng) for _ in range(PROMPTS)]
            prompts = [p for p, _ in asked for _ in range(G)]
            out = toylm.generate(model, prompts, MAX_NEW, temperature=1.0, seed=10_000 * seed + step)
            r = torch.tensor([reward(o, asked[i // G][1]) for i, o in enumerate(out)]).view(PROMPTS, G)
            varied = r.std(1, unbiased=False) > 0
            flat.append(1 - varied.float().mean().item())
            keep = torch.ones(PROMPTS, dtype=torch.bool) if keep_flat else varied
            if not keep.any():
                continue
            use = [i for i in range(len(out)) if keep[i // G]]
            adv = grpo_advantages(r)[keep].flatten()
            ids, mask, _ = tensors([(prompts[i], out[i]) for i in use])
            with torch.no_grad():
                old = token_logprobs(model(ids), ids)
                ref_logits = base(ids) if kl_weight else None
            for _ in range(2):
                logits = model(ids)
                loss = grpo_loss(token_logprobs(logits, ids), old, adv, mask, length_normalize=normalize)
                if kl_weight:
                    loss = loss + kl_weight * mean_kl(logits, ref_logits, mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if step % 25 == 0:
                rows.append({"setting": label, "seed": seed, "step": step, "zero_variance_fraction": float(np.mean(flat)),
                             **evaluate(model, seed)})
        print(f"{label:32s} seed {seed}: {show(rows[-1])}  zero-variance groups {np.mean(flat):.2f}")
path = labkit.write_run(LAB, "grpo", rows, {
    "question": "What do KL and length normalization do to drift and to length by correctness?",
    "workload": {"configuration": f"{STEPS} steps, {PROMPTS} prompts x G={G}, 2 updates per batch, lr {LR}, KL weight {KL_WEIGHT}"},
    "aggregated_metrics": {"rows": rows},
    "known_limitations": ["toy task with free filler letters", "two seeds", "loss normalization changes the update size too"]})
print(f"wrote {len(rows)} rows to {path}")
