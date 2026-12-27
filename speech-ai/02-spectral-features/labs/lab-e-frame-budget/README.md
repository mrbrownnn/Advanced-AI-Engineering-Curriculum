# LAB E — Frame Rate and Augmentation Budget

**Hardware**: CPU
**Effort**: 2h

Spec: [README §06 LAB E](../../README.md#lab-e--frame-rate-and-augmentation-budget) (Lesson 2.7).

## Situation

A team moves from a 10 ms, 80-bin frontend to a 20 ms, 128-bin one to save encoder time.
The SpecAugment config is copied without a change. You will work out what the new frontend
costs in the encoder, check the attention part with a clock, and find out what the copied
masks now cover.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/budget.py`, in this order: `frames`, `positions`, `samples_per_position`,
`attention_ratio`, `rederive`, `longest_time_mask`, `draw_masks`, `apply_masks`,
`masked_fraction`. The tests and `run_budget.py` need nothing else.

`run_masks.py` also uses your Labs A, B and C to compute features, and the provided toy
recognizer in `../_shared/toy_asr.py`. **Its error rates belong to the toy only.**

## BREAK

1. Fill masks with 0 under the Whisper scaling and compare with a mean fill. The
   experiment does this for three scenes. Explain why the scenes disagree.
2. Draw SM masks for a 3 s utterance. Which of the two width limits is active?

This lab has no planted bug. Lab C has one.

## Coverage of the spec

| §06 item | Here | Left for a real encoder |
|---|---|---|
| Hop, stem stride, positions | exact arithmetic | read both from your checkpoint's config |
| Attention time per layer | wall clock of one plain attention layer on your CPU | profile your encoder on its hardware, with its attention kernel |
| `n_mels` and mask parameters | measured coverage over many draws | |
| Masks with zero against mean | effect on a recognizer that was trained without masks | train with each policy and compare error rates |
| Time warping | not included | |

## Run

```bash
cd 02-spectral-features/labs/lab-e-frame-budget
python -m pytest tests -q
python experiments/run_budget.py           # writes results/<stamp>-budget/
python experiments/run_masks.py            # writes results/<stamp>-masks/
```

## Submit

`report.md`, your `starter/budget.py`, and the `results/` directories you cite.
