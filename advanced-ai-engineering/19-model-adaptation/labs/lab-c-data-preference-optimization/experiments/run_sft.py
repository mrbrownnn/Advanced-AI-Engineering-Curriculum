"""Lab C experiment 1: leakage, loss mask, chat template, and the collator.

    python experiments/run_sft.py
"""
from common import LAB, accuracy, batches, labkit, sft, tensors, toylm, w  # isort: skip
import numpy as np
import torch
from bugged_collator import collate, collated_loss
from data import Example, build_sft_set, contaminated_eval_items
from losses import loss_share

SEEDS, EPOCHS, EVAL_DAY = (0, 1, 2), 8, 60
rng = np.random.default_rng(21)


def tickets(n):
    return [w.ticket_fields(rng, note=13) for _ in range(n)]


def example(i, f, source, trusted, day):
    return Example(f"{source}-{i}", tuple(w.ticket_prompt(f)), tuple(w.full_record(f)), source, trusted, day)


evaluation, extra = tickets(200), tickets(400)
eval_pairs = [(w.ticket_prompt(f), w.full_record(f)) for f in evaluation]
# 80 mined tickets are re-submissions of evaluation tickets 0-79. In the first 40 the last
# letter of the note is missing. In the next 40 it is replaced by another letter.
copies = ([(*f[:3], f[3][:-1]) for f in evaluation[:40]]
          + [(*f[:3], (*f[3][:-1], w.LETTER + (f[3][-1] - w.LETTER + 1) % w.N_LETTER)) for f in evaluation[40:80]])
mined = ([example(i, f, "agent-desk", True, int(rng.integers(0, 66))) for i, f in enumerate(extra[:160])]
         + [example(i, f, "resubmitted", True, int(rng.integers(0, 60))) for i, f in enumerate(copies)]
         + [example(i, f, "partner-form", False, 5) for i, f in enumerate(extra[160:180])])
kept, manifest = build_sft_set(mined, [p for p, _ in eval_pairs], eval_start_day=EVAL_DAY)
trusted = [m for m in mined if m.trusted]
hit = contaminated_eval_items([m.prompt for m in trusted], [p for p, _ in eval_pairs])
print(f"manifest {manifest}\ncontaminated evaluation items: {len(hit)}/{len(eval_pairs)} found, 80 planted")


def pairs(examples):
    return [(list(e.prompt), list(e.response)) for e in examples]


def other_template(items):
    swap = {w.USER: w.ALT_USER, w.ASST: w.ALT_ASST}
    return [([swap.get(t, t) for t in p], r) for p, r in items]


clean = pairs(kept)
# Same size as the leaky set, so that only the leak differs and not the amount of data.
refill = [(w.ticket_prompt(f), w.full_record(f)) for f in extra[180:180 + len(trusted) - len(kept)]]
ARMS = {"leaky": (pairs(trusted), True), "dedup, same size": (clean + refill, True), "dedup": (clean, True),
        "dedup, no mask": (clean, False), "dedup, other template": (other_template(clean), True)}
ids, response, every = tensors(clean)
with torch.no_grad():
    logits = toylm.load_base()(ids)
print(f"before training: response token share {float(response.sum() / every.sum()):.3f}, "
      f"response loss share {loss_share(logits, ids, response, every):.3f}")
GROUPS = {"found_copies": [eval_pairs[i] for i in hit],
          "missed_copies": [eval_pairs[i] for i in range(80) if i not in set(hit)],
          "no_copy": [eval_pairs[i] for i in range(80, 200) if i not in set(hit)]}
rows = [{"part": "manifest", **manifest, "contaminated_eval_items": len(hit)}]
for arm, (train, mask_prompt) in ARMS.items():
    for seed in SEEDS:
        model = sft(train, epochs=EPOCHS, seed=seed, mask_prompt=mask_prompt)
        with torch.no_grad():
            share = loss_share(model(ids), ids, response, every)
        row = {"part": "sft", "arm": arm, "seed": seed, "examples": len(train), "all_eval": accuracy(model, eval_pairs),
               **{g: accuracy(model, items) if items else None for g, items in GROUPS.items()},
               "own_template": accuracy(model, other_template(eval_pairs)) if "template" in arm else None,
               "loss_share_after": share}
        rows.append(row)
        own = "" if row["own_template"] is None else f"  under the training template {row['own_template']:.3f}"
        print(f"{arm:22s} n={len(train)} seed {seed}: evaluation {row['all_eval']:.3f}  copies found / missed / no copy "
              f"{' / '.join('n/a' if row[g] is None else format(row[g], '.3f') for g in GROUPS)}  response loss share {share:.3f}{own}")


def with_collator(seed):
    """SFT through the collator on a free-text answer: the letters of the note, in order."""
    todo = [(w.chat([w.TICKET, *f[3][: 2 + i % 6]]), [*f[3][: 2 + i % 6], w.EOS]) for i, f in enumerate(extra)]
    model, order = toylm.load_base(), np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(6):
        for chosen in batches(todo[:300], 32, order):
            loss = collated_loss(model, collate(chosen))
            opt.zero_grad()
            loss.backward()
            opt.step()
    out, test = toylm.generate(model, [p for p, _ in todo[300:]], 12), todo[300:]
    return {"part": "collator", "seed": seed, "final_loss": loss.item(),
            "exact": float(w.grade(out, test).mean()),
            "starts_right": float(np.mean([o[: len(r) - 1] == r[:-1] for o, (_, r) in zip(out, test)])),
            "extra_tokens": float(np.mean([len(o) - len(r) for o, (_, r) in zip(out, test)]))}


for seed in SEEDS:
    rows.append(with_collator(seed))
    print("collator:", {k: round(v, 3) for k, v in rows[-1].items() if k != "part"})
path = labkit.write_run(LAB, "sft", rows, {
    "question": "How much of the target gain is leakage, and what do mask and template change?",
    "workload": {"configuration": f"toy base model, full fine-tuning, {EPOCHS} epochs, {len(eval_pairs)} evaluation tickets"},
    "aggregated_metrics": {"manifest": manifest},
    "known_limitations": ["synthetic tickets; the share of re-submitted tickets is an assumption", "one learning rate"]})
print(f"wrote {len(rows)} rows to {path}")
