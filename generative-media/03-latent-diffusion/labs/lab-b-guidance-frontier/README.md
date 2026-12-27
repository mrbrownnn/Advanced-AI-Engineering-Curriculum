# LAB B — Guidance Sweep Frontier

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons GM3.3-GM3.4).

## Situation

A team wants to change its guidance scale and has heard that "rescale fixes saturation". You must
show what guidance buys, what it costs, and whether rescale still helps when both settings are
compared at the **same alignment** instead of the same scale.

The world is a **toy** with 12 kinds of tiny images (4 colors x 3 patterns). Its denoiser is exact:
it has a formula and makes no model error. So any side effect of guidance that you see comes from
the guidance rule, not from a badly trained network. The alignment score is a cosine to a known
target image. It stands in for a CLIP score and is not one.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/guidance.py`: the guidance rule, the two scale conventions, call counting, rescale.
2. `starter/conditioning.py`: packing a prompt into a fixed token length without losing the end
   silently, and single-head cross-attention.
3. `starter/sampler.py`: the sampling loop with one batched denoiser call per step.
4. `starter/metrics.py`: HSV saturation, seed diversity, and the matched-alignment comparison.

Provided, read it: `toy_world.py` has the prompts, the exact denoiser, the noise schedule, the
decoder with its hard clip, and the alignment score. The toy denoiser receives the prompt as a set
of allowed modes. It does not use your `cross_attention`; the tests do.

## BREAK

`run_breaks.py` runs these. Write down the symptom you expect for each one first.

1. A very high scale, w = 50.
2. The same number sent to a tool with the other convention. Compare the damage at 7.5 and 1.5.
3. The unconditional branch dropped "to save half the compute", with the scale still applied.
4. A prompt whose last word group does not fit into the token limit.

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Seven scales, 20 and 50 steps | yes | the same grid with your sampler |
| Rescale on or off | phi = 0.7 | several values of phi |
| Negative prompt on or off | a competing color | your usual negative prompt |
| CLIP score | replaced by a cosine to a known target | CLIP score |
| Saturation | HSV S, as in the lesson | the same |
| Perceptual distance over 4 seeds | root-mean-square pixel distance | a perceptual distance |
| Time per image | real time of the toy | device time of your pipeline |
| Denoiser calls | exact count | the same count, checked in a trace |

## Run

```bash
cd 03-latent-diffusion/labs/lab-b-guidance-frontier
python -m pytest tests -q
python experiments/run_sweep.py      # under 10 s
python experiments/run_breaks.py     # under 1 s
```

Results go to `results/<stamp>-*/`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
