# LAB A — Token Budget and Attention Pattern Bench

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM7.1, GM7.2, GM7.4).
You need `torch` (CPU is enough) as well as the packages in `LABS.md`.

## Situation

A product team asks for a clip: seconds, frames per second, resolution. Before anyone
rents a GPU you must say how many tokens that is, what attention will cost, and whether
cheaper factored attention can still follow the motion. You will write the calculator,
then check the attention formulas against real kernels on your own CPU.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/budget.py`: request to frames, latent shape, tokens, score entries, FLOPs and
   seconds. A request that does not fit the VAE must be refused, not rounded.
2. `starter/attention.py`: full, spatial and temporal attention over a `(T, S, d)` grid,
   the impulse test, a timer that takes its clock as an argument, and a log-log slope.

Three kinds of numbers appear here. Keep them apart in your report:

- **arithmetic**: tokens, entries, FLOPs;
- **illustrative seconds**: FLOPs divided by an assumed 400 TFLOP/s. Nothing was timed;
- **real measurements** of PyTorch on your CPU, and error rates of tiny trained models.

## BREAK

1. Take F = 48 to 53 with `ct = 4`. How many frames would a silent floor drop for each?
   Which one shows the largest loss, and would a viewer notice it?
2. In `temporal_attention`, replace the axis swap with `reshape(S, T, d)`. The output shape
   is still right and nothing crashes. Run `impulse_reach` on frame 0 and draw the map.
   Then restore the correct version.
3. Before `run_motion.py`, predict which of these can copy a payload along a moving object:
   two full layers, space then time, time then space. Write down why for each. The
   objects either stay still, all move by the same step, or move independently.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Duration, fps, resolution, patch size | `run_budget.py` | your model's own contract |
| T and S at toy scale, both patterns, time | `run_scaling.py`, real CPU times | GPU kernels and larger T, S |
| Peak memory per call | process growth, stored scores against the fused kernel | device memory counters |
| Sampling FLOPs and seconds | formula with an assumed rate | profile one denoiser call and compare |
| Latent shape of a real clip | not covered | encode F and F + 1 frames with a pretrained VAE (Lesson GM7.1) |
| Motion that factoring may lose | `run_motion.py`, a toy matching task | fast motion in generated video |

## Run

```bash
cd 07-video-generation/labs/lab-a-token-budget
python -m pytest tests -q
python experiments/run_budget.py      # arithmetic
python experiments/run_scaling.py     # real CPU times; close other programs first
python experiments/run_motion.py      # trains 18 tiny models, about 20 s
```

## Submit

`report.md`, your `starter/`, the time-against-T plot (or table) with the formula next to
it, and the `results/` directories you cite.
