# LAB A — A Tiny DiT from Scratch

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM4.1-GM4.3).

## Situation

You need a DiT whose cost you can predict before you run it. That requires three things you can
check: patches that hold the pixels you think they hold, blocks that start as the exact
identity, and counts that agree with the code. A colleague also gives you a weight
preparation routine that passes the step-0 checks. You will find out if that is enough.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Work in this order. Each file's docstrings give the exact contract.

1. `starter/patch.py`: `num_tokens`, `patchify`, `unpatchify`.
2. `starter/dit.py`: `modulate`, `DiTBlock.forward`, `initialize_conditioning`.
3. `starter/accounting.py`: parameters, the lesson's FLOP formula, and a full count that also
   covers the layers the lesson ignores.

Provided, read them: the rest of `dit.py` (attention, MLP, embeddings, wiring),
`profile_flops` (PyTorch's own counter), and `toy_task.py` (synthetic latents and a training loop).

The tests also build DiT-XL/2 on PyTorch's "meta" device. Tensors there have shapes but no
storage, so 675 M parameters cost no memory and the profiler still counts.

## BREAK

1. `run_breaks.py` leaves 0.01 in a gate bias. Which check sees it? Does training suffer?
2. It also cuts tokens as strips of the flattened grid. That still round-trips. Which check
   sees it, and what does it cost in training?
3. Compare your FLOPs with a profiler that counts multiply-accumulates. What error do you
   get, and why is that error easy to recognise?
4. Planted bug: `starter/bugged_init.py` prepares a model for training. The model starts as
   the identity, has the right parameter count, and its loss falls. It ends much worse than a
   healthy model. Get your `dit.py` right first, because the routine works on it. Then find
   the cause by measuring, and fix it in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for you or a real model |
|---|---|---|
| Patchify, block, unpatchify, identity check | built and tested | loading a released checkpoint |
| Parameter and FLOP counts over d, L, p, latent size | exact, 54 tiny configurations and 4 DiT-XL shapes | |
| Profiler comparison | PyTorch's FLOP counter | a second profiler with its own convention |
| CPU forward time | recorded, illustrative only | GPU time (LAB B) |
| Bias, axis swap, MAC convention | experiments and prompts | |

The training runs use a 32-wide model on synthetic plane waves. They show that a defect
matters for learning. They say nothing about image quality.

## Run

```bash
cd 04-diffusion-transformers/labs/lab-a-tiny-dit
python -m pytest tests -q
python experiments/run_accounting.py     # writes results/<stamp>-accounting/
python experiments/run_breaks.py         # writes results/<stamp>-breaks/ (about 30 s)
```

## Submit

`report.md`, your `starter/` with the repaired routine, and the `results/` directories you cite.
