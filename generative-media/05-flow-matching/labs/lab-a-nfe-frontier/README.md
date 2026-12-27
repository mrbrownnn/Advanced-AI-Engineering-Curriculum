# LAB A — Toy Flow Matching and the NFE Frontier

**Hardware**: CPU
**Effort**: 1.75h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM5.1-GM5.3).

## Situation

You train a velocity network and must choose a sampler for it. Each network evaluation costs
money, so solvers are compared at equal NFE, not at equal steps. You will write the loss and
the solvers, map quality against NFE, and then break the time contract to see what that looks like.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/flow.py`: the path, its target, the two conversions, and the loss.
2. `starter/solvers.py`: the time grid with its shift, Euler, Heun, and NFE accounting.

Provided, read it: `starter/toy.py` has the target (eight Gaussians on a circle), the network,
the training loop, an NFE counter, and the metric (sliced Wasserstein distance).
It also has `exact_field`, the marginal velocity in closed form. A network has training
error and solver error. The exact field has only solver error, so it separates the two.

Two outputs need care:

- **`sliced_w2`** is not 0 for a perfect model. Two fresh target samples are a small distance
  apart. The experiment prints that floor. Differences below it are not evidence.
- **`solver_error`** compares each sample with a near-exact solve of the *same* field from the
  *same* noise. It keeps falling when `sliced_w2` has stopped.

## BREAK

`run_breaks.py` has four broken or changed time contracts next to the correct one:

1. `t` flipped at inference.
2. The network trained with a `t` that does not match its `x_t`.
3. A shift of 3, applied correctly.
4. The same shift applied to `t` instead of to the noise level.

For each: is it visible at 4 NFE? Does it go away with more NFE? Which logged value would
expose it without looking at a sample? No error is raised in any of them.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Solver, NFE, uniform or shifted grid, convention | experiments; edit `SHIFTS` to add shift 2 | the reference pipeline's own grid |
| Sliced Wasserstein, wall time per sample | experiment (`us_per_sample` in `raw.jsonl`) | an image metric and GPU time |
| Trajectory plot | `trajectories.svg` in the results directory; open it in a browser | |
| Loss curve | rows with `"kind": "loss"` in `raw.jsonl` | |
| Flipped convention, mismatched training time | experiment | a trace of the grid and output norms (Incident GM5.1) |

## Run

```bash
cd 05-flow-matching/labs/lab-a-nfe-frontier
python -m pytest tests -q
python experiments/run_frontier.py     # writes results/<stamp>-frontier/
python experiments/run_breaks.py       # writes results/<stamp>-breaks/
```

Each experiment takes about 20 to 40 seconds on one CPU thread.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
