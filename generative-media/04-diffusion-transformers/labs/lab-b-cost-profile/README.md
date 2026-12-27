# LAB B — Resolution and Sampling Cost Profile

**Hardware**: CPU (optional GPU script)
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons GM4.3-GM4.4, Incident GM4.1).

## Situation

A capacity plan says that 1024 px costs four times as much as 512 px. You will check that
claim in three ways: exact FLOP arithmetic, real timings of a small model on your CPU, and a
simulated DiT-XL/2 service. The service also has a stage report that the team uses to decide
what to optimise. You will audit it.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/cost_model.py`: tokens, FLOPs, attention share, score memory, batch limit.
2. `starter/profiler.py`: a timer that is correct on a device that returns early, local
   scaling exponents, and the decode share.
3. `starter/sampling.py`: classifier-free guidance as one doubled batch or as two calls.

Provided, read them: `timing_model.py` (random-weight DiT layers, fused or unfused, and a toy
decoder) and `sim_device.py` (an accelerator with a work queue).

**`sim_device.py` is a simulation.** Its speeds, memory size and decode cost are assumptions.
Seconds from it are results about those assumptions.

## BREAK

1. Run the largest token count with the unfused kernel, on your CPU and in the simulation. What
   grows, and what else changes?
2. Raise the batch until the simulated device runs out of memory. Predict the limit with your
   `max_batch` first. Which allocation sets it?
3. Compare batched guidance with two calls. Does either change the FLOPs?
4. Planted bug: `starter/bugged_sampler.py` returns a stage report. The stages add up to the
   total, and the total is right. The report still sends you to optimise the wrong stage. Get
   `cost_model.py` right first, because the simulation uses it. Then find the bug by changing one
   input at a time, and fix it in place. `tests/test_break.py` stays red until you do.

Fix the bug before you use the output of `run_simulated_service.py`.

## Coverage of the spec

| §06 item | Here | Left for a GPU and trained weights |
|---|---|---|
| Growth with N, S and g | real CPU timing of a 64-wide model | DiT-XL shapes: `experiments/gpu_profile.py` |
| Fused against unfused, batched guidance | CPU timing and simulation | `gpu_profile.py` |
| Peak memory, out of memory | simulated limits, exact score bytes | `gpu_profile.py` |
| Fraction of the device's peak | the function | `gpu_profile.py --peak <FLOP/s>` |
| Precision | not covered on CPU | `gpu_profile.py --precision` |
| VAE decode time | toy decoder, assumed cost in the simulation | time the SD VAE that `sample.py` loads |
| The two released checkpoints at their native sizes | not covered | run `sample.py` at the pinned commit |

`gpu_profile.py` was not executed on a GPU by the author; only its `--device cpu --tiny` mode was.
It uses random weights, so it is for timing only. Never report images from it.

## Run

```bash
cd 04-diffusion-transformers/labs/lab-b-cost-profile
python -m pytest tests -q
python experiments/run_cpu_profile.py           # real CPU timing; close other programs first
python experiments/run_simulated_service.py     # exact arithmetic and simulated seconds
python experiments/gpu_profile.py               # optional, needs a GPU
```

## Submit

`report.md`, your `starter/` with the repaired sampler, and the `results/` directories you cite.
