# LAB A — Control Surfaces: Guidance, Strength, and ControlNet Scale

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM6.1 and GM6.2).

## Situation

You own the request API of an image generator. Three knobs are exposed: guidance scale, image-to-image strength, and
ControlNet scale. Product asks what each one does to the image, and finance asks what each one does to the bill.
You will build the sampling loop and a control branch, predict the cost of a request, and then measure all three knobs.

The generator is a real diffusion model, but a tiny one: 16x16 synthetic shapes, four prompts (disc, square, cross,
ring), trained weights in `../_shared/fixtures`. There are two versions of it. For one, 30% of the training captions
were replaced by a random shape, as a stand-in for noisy web captions. For the other, all captions were right.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Work out E (branch evaluations) and F
(forward calls) per image by hand first:

| Request, 30 steps | E | F |
|---|---|---|
| w = 5, batched branches | | |
| w = 5, separate branches | | |
| w = 1 with a negative prompt | | |
| w = 5, guidance on schedule indices 8-19 only | | |
| w = 5, image-to-image at strength 0.6 | | |
| w = 5, strength 0.6, guidance on schedule indices 8-19 only | | |

## What to build

1. `starter/pipeline.py`: the guidance formula, the steps that run, the request cost, and `generate`, the sampling loop.
   The noise schedule and the DDIM step are provided.
2. `starter/control.py`: a zero convolution and a ControlNet branch on a frozen base.
3. `starter/metrics.py`: CLIP-style score, edge F1, and diversity.

Read `../_shared/nets.py` first. `experiments/` needs all three files.

## BREAK

There is no planted bug in this lab. Break the system yourself; the experiments run these cases and you explain them.

1. A negative prompt at `w = 1`. How much does the image change, and what does the call log say?
2. Image-to-image at strength 1.0. Does the init image still matter? Swap it and measure. Then look at `ABAR[-1]`.
3. A control map at the wrong resolution. Your `generate` refuses an 8x8 map. Resizing it to 16x16 satisfies the shape
   check. Is the result as good as with a proper map? Which metric tells you?

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Guidance scale, strength, ControlNet scale, 5 seeds | measured on the toy model | the same sweep with `diffusers` and your prompts |
| CLIP score | a toy encoder trained on the same shapes | CLIP, with the implementation named |
| Edge F1, diversity | measured, 16-d toy features | Canny edges; features of a public encoder |
| Denoiser calls | exact, checked with a hook | the same hook on your pipeline |
| Wall time | your CPU, one run | GPU with warm-up and synchronization |
| IP-Adapter, LoRA, inpainting | not covered | Lesson GM6.2 guided practice |

## Run

```bash
cd 06-image-generation/labs/lab-a-control-surfaces
python -m pytest tests -q
python experiments/run_guidance.py     # about 15 s, writes results/<stamp>-guidance/
python experiments/run_control.py      # about 15 s, writes results/<stamp>-control/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
