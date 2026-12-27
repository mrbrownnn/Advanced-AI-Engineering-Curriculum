# LAB A — Toy 2-D Diffusion From Scratch

**Hardware**: CPU
**Effort**: 1.75h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM2.1, GM2.2, GM2.4; Incident GM2.1).

## Situation

You own a small diffusion model. Its weights are fine. Its settings live in a separate
file, and somebody may change that file. You will build the schedule, the targets and the
loss, train the model on 2-D points, and then break one setting at a time. The question is
what each break looks like, and whether you could tell from the samples alone.

The data is a mixture of five small Gaussian clusters. Two facts make it useful:

- its best possible denoiser is known in closed form (`toy.py`). You can run every break on
  a **perfect** model and on a **trained** one, and so separate a wrong setting from weak training;
- its mean and spread stand in for the brightness and contrast of an image.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. For each break,
write down the direction of the location error and of the spread, not only "worse".

## What to build

In this order:

1. `starter/schedules.py`: linear and cosine schedules, alpha-bar, SNR, closed-form noising.
2. `starter/targets.py`: the three targets, conversion to (x0, noise), and the score.
3. `starter/objective.py`: the per-example loss and its mean per noise level.
4. `starter/distance.py`: the sliced Wasserstein distance.
5. `starter/contract.py`: a guard that compares a checkpoint's settings with a sampler's.

Provided, read them: `toy.py` (data and perfect denoiser), `network.py` (MLP and training
loop), `reverse.py` (the full 1,000-step reverse chain, written with your score).

Array index `i` is the README's step `t = i + 1`. The last trained index is 999.

## Read the measurements

- `distance`: compare it with two baselines that each experiment prints: fresh data (the
  noise floor) and one plain Gaussian with the right mean and covariance.
- `location error` and `spread ratio`: one value per axis. Correct is 0 and 1.
- `near a mode`: the fraction of points inside a cluster. Fresh data gives 0.99.
- `+-` is the standard deviation over 3 sampling replicates of 2,000 points. An error much
  larger than it is systematic. There is only one training run per cell, so small
  differences between trained cells may be training luck.

## BREAK

`run_breaks.py` changes one field per cell. For each cell answer three questions in the report:

1. Is the error systematic, or does it look like random noise?
2. Would you notice it by looking at single points (`near a mode`), or only from the whole cloud?
3. Does the perfect denoiser show it too? If yes, more training cannot fix it.

The planted bug of this module is in LAB B.

## Coverage of the spec

| §06 item | Here | Left for you or a real model |
|---|---|---|
| Schedules, three targets, training, sampling | experiment 1 | a spiral or other data: write its sampler and pass it to `train` |
| Data scaling (0..255 against -1..1) | experiment 2 | |
| Schedule, target and start-step mismatch | experiment 2 | combinations of two faults |
| Loss per noise-level bucket | experiment 1, with the lowest possible loss beside it | |
| Scatter plots | text plots; `raw.jsonl` stores 200 points per cell | nicer plots with your own tool |
| Contract of a real checkpoint | guard on dictionaries | read the fields of §05 from a real scheduler configuration and pass them to your guard |

## Run

```bash
cd 02-diffusion/labs/lab-a-toy-diffusion
python -m pytest tests -q
python experiments/run_training.py     # writes results/<stamp>-training/, under a minute
python experiments/run_breaks.py       # writes results/<stamp>-breaks/, under a minute
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
