# LAB B — Metric Noise Floor and Serving Frontier

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons GM6.3 and GM6.4, Incident GM6.1).

## Situation

A 4-step distilled model is ready to replace the 28-step model. The proposal shows one FID per model and one median
latency. Before you sign, you need three answers. Is the FID difference larger than sampling noise? Does it hold for
every kind of prompt? What happens to the slow requests?

The two models are real but tiny. They draw 16x16 synthetic shapes for four prompts: disc, square, cross, and ring.
The distilled model learned from the full model's guided outputs for disc, square, and cross. **Ring was left out of the
distillation on purpose**, to stand for traffic that nobody thought of. The images were generated in advance; you get their
16-dimensional features from a toy encoder. **All times are simulated** from the assumptions in `starter/device.py`.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/quality.py`: FID, the real-vs-real floor, the rule that compares two models with it, and the number of wins
   that a blinded comparison needs.
2. `starter/serving.py`: per-image time from components, stage timing on an asynchronous device, a first-come
   first-served queue, latency gains at a quantile, and the frontier.

`starter/device.py` is provided: assumed stage times, a simulated accelerator, and a traffic generator. Read it.

## BREAK

1. Planted bug: `starter/bugged_fid.py` is a streaming FID service. It uses little memory and passes its smoke test,
   and its values look normal. For some jobs they are wrong. Get your `frechet` right first, because the service uses it.
   Then find the bug by measuring: compare the service with your `fid` while you change one thing at a time. Fix it in
   place, still without storing images. `tests/test_break.py` stays red until you do.
2. Mismatched resize: the first experiment sends one side of a real-vs-real comparison through a different resize.
   Compare that FID with the difference between the two models.
3. Missing synchronization: the second experiment also times the stages with a single sync at the end. Which stage would
   that profile tell you to optimize?
4. Distilled prompts only: compare the two models without the ring prompt. Which model would you have shipped?

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| FID by n, real-vs-real spread, prompt slices | measured on toy features | Inception features of your images; n well above 2048 |
| Steps, guidance on/off, batch size | five configurations, batch 1 and 4 | your models and schedulers |
| CLIP score | share of right shapes by the toy encoder | CLIP score on your prompts |
| Preference-model score | not covered | for example ImageReward, at matched guidance strength |
| 20-pair blinded human comparison | only the number of wins needed | the comparison itself, with shuffled sides |
| Per-stage latency, P50/P99, images per second | simulated | GPU timing with synchronization, real load |

## Run

```bash
cd 06-image-generation/labs/lab-b-noise-floor-frontier
python -m pytest tests -q
python experiments/run_noise_floor.py     # seconds, writes results/<stamp>-noise-floor/
python experiments/run_frontier.py        # seconds, writes results/<stamp>-frontier/
```

## Submit

`report.md`, your `starter/` with the repaired service, and the `results/` directories you cite.
