# LAB A — Dyna-Q versus Q-Learning at a Matched Real-Step Budget

**Hardware**: CPU
**Effort**: 1.25h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons WM1.1, WM1.2, WM1.4).

## Situation

Two agents learn the same small maze. Q-learning uses each real step once. Dyna-Q also
stores the step in a learned model and makes `n` extra updates from that model. Your job is
to say how many **real** steps this saves, and when the stored model does harm.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/accounting.py`: returns, horizons, the update budget, the uncertainty of a
   counted probability, and the two metrics: real steps to target, and a median that keeps
   the seeds that never arrived.
2. `starter/agent.py`: the count-based model (`observe`, `probability`, `sample`), the
   Q-learning update, and `learn`. The constructor and `act` are given.

Provided, read them: `gridworld.py` has the maps, the slip, the silent wall move, and an
exact evaluator. `runner.py` is the training loop. Evaluation solves the true map, so it
costs no real steps and adds no noise.

Read the docstring of `Grid.step` with care. It says what `next_state` means when an episode ends.

## BREAK

1. Run `run_wall_move.py`. The opening in the wall moves after 2,000 real steps and the
   stored model is stale. Compare `window=None` (keep every outcome) with `window=1` (keep
   the latest). Then name a second reason for slow recovery that has nothing to do with the model.
2. Planted bug: `starter/bugged_agent.py` is a compact Dyna-Q that runs in the same loop.
   Its counters are right and its values look smooth. Find the bug by measuring, not only by
   reading. Fix it in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| n in {0, 5, 20, 50}, slip, map change | experiments | a larger map, or your own task |
| Real steps to target, median over 10 or more seeds | 20 seeds (fixed map), 10 seeds (wall move) | more seeds if your interval is too wide to decide |
| Total updates and time | exact count, CPU time of plain Python | cost on your hardware and with a neural model |
| Recovery after a wall move | experiment, on a map without slip | the same with slip: pass `slip` to `Grid` |
| Q-learning baseline | two step sizes, the better one is used | a strong modern baseline (§05) on a continuous task |

## Run

```bash
cd 01-model-based-learning/labs/lab-a-dyna-real-steps
python -m pytest tests -q
python experiments/run_real_steps.py     # about 30 s, writes results/<stamp>-real-steps/
python experiments/run_wall_move.py      # about 30 s, writes results/<stamp>-wall-move/
```

One test (`test_act_...`) passes from the start, because `act` is given.

## Submit

`report.md`, your `starter/` with the repaired agent, and the `results/` directories you cite.
