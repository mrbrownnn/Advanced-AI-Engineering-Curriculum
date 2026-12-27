# LAB A — Build and Ablate a Small RSSM

**Hardware**: CPU
**Effort**: 1.75h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons WM2.1-WM2.3). Needs CPU `torch`.

## Situation

An RSSM has two state paths and several loss tricks. Each is said to fix one problem.
You will build a small one, remove the parts one at a time, and see which test case breaks.

The world is synthetic (`starter/world.py`, read it first). A frame is 11 numbers, not an
image. It holds three separate difficulties: a position that moves with the action, an
object that appears left or right at random, and a cue shown once that decides a reward
up to 50 steps later. A model trains in seconds.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.
Predict each ablation against each test case, not one overall ranking.

## What to build

1. `starter/losses.py`: the KL, the two balanced terms with free bits, symlog, two-hot.
   The training loop uses only the KL terms. The transforms are checked by tests.
2. `starter/rssm.py`: probabilities with 1% uniform, straight-through sampling, the
   recurrent step with its ablation switch, `observe`, and `imagine`.
3. `starter/evaluate.py`: open-loop prediction, error by horizon, the energy score, and
   a linear probe.

Provided: `world.py`, `train.py`, the networks inside `rssm.py`, and `experiments/common.py`.

## Read the numbers correctly

- **Position error** is on decoded frames, divided by their variance. 1 is as bad as the mean frame.
- **Recall accuracy** is the sign of the predicted reward. 0.5 is a coin flip.
- **Energy score** judges a set of samples; lower is better. For the object after a drop, perfect
  sampling gives 0.354 and always answering "half left, half right" gives 0.707. Squared
  error is printed beside it. Compare what the two metrics say, and explain it.
- **Probe R^2** is given for z alone and for (h, z). Decide which one shows collapse.

## BREAK

1. Planted bug: `starter/bugged_openloop.py` averages the open-loop error over many start
   points. It runs and its curves look reasonable. The experiment prints it next to your own
   evaluator (it stops at H = 30). Compare the two curves for every variant. Find the cause
   by measuring, then fix it in place. `tests/test_break.py` stays red until you do.
2. The random object and the long-memory cue of §06 are part of the world. Name the variant that each one breaks.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Deterministic and stochastic path on/off | experiment 1 | images, larger states |
| Free bits, beta_rep | experiment 2 | long training runs |
| beta_dyn | option `--beta-dyn` of experiment 2 | a full sweep |
| Error at H = 1, 5, 15, 50 | decoded position | decoded images or a state probe |
| KL per step, probe accuracy, training time | both experiments | GPU time per imagined step |
| Random object, 30-step cue | part of the world | the same test in your own environment |

## Run

```bash
cd 02-latent-world-models/labs/lab-a-rssm-ablation
python -m pytest tests -q
python experiments/run_ablation.py --seeds 3   # about 1 minute; the default is 1 seed
python experiments/run_collapse.py --seeds 3   # about 1 minute; the default is 1 seed
```

Use at least 3 seeds for the numbers you report. Each seed is one row of `raw.jsonl`.

## Submit

`report.md`, your `starter/` with the repaired evaluator, and the `results/` directories you cite.
