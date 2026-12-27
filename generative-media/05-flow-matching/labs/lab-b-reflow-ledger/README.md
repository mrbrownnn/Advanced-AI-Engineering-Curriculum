# LAB B — One Round of Reflow

**Hardware**: CPU
**Effort**: 1.25h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson GM5.4).

Needs your finished LAB A `flow.py` and `solvers.py`. The tests and experiments import them.

## Situation

The LAB A model needs many evaluations per sample. Reflow promises good samples in one or two,
for a one-time cost. You will run one round, measure whether the paths became straight, and
decide whether the cost is repaid.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/reflow.py`: pair generation, the straightness S, the one-time cost, the cheapest
acceptable NFE, and the break-even volume.

Provided: `experiments/common.py` trains the base model and runs a reflow round that continues
from its weights. `starter/bugged_pairs.py` holds the pairs in memory and hands out batches.

## BREAK

1. Planted bug: `starter/bugged_pairs.py`. The reflow run finishes, raises no error, and its
   samples at 32 NFE look like those of the base model. Run `run_reflow.py` once before you fix
   anything and keep the result. Find the bug by measuring: the loss of every step is in
   `raw.jsonl`. Fix it in place. `tests/test_break.py` stays red until you do. Then run both
   experiments again.
2. `run_ablation.py` generates pairs with only 2, 4 or 8 solver steps. Does a low S mean a good
   model? `gap_to_pair_solver` is the distance between the model's outputs and those of the
   solver that made its pairs. `gap_to_accurate_solver` uses 128 steps instead.

An NFE is called acceptable when its distance is within 15% of the base model at 32 NFE. This
rule was fixed before the runs. Compare that margin with the printed floor before you trust it.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Straightness and quality versus NFE, before and after | experiment, three seeds | an image metric on your checkpoint |
| Pairs, generation steps, training length | experiment, one seed | the same sweep at your scale |
| Forward-equivalent cost and break-even | arithmetic; 3 per training step is assumed | measured cost of a training step |
| Pairs from too few solver steps | experiment | |
| A second round (Lesson GM5.4 knowledge check) | one arm, one seed | |

## Run

```bash
cd 05-flow-matching/labs/lab-b-reflow-ledger
python -m pytest tests -q
python experiments/run_reflow.py       # writes results/<stamp>-reflow/
python experiments/run_ablation.py     # writes results/<stamp>-ablation/
```

Each experiment takes about 20 to 40 seconds on one CPU thread.

## Submit

`report.md`, your `starter/` with the repaired buffer, and the `results/` directories you cite,
including the run from before the fix.
