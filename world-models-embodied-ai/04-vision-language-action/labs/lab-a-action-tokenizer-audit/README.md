# LAB A — Action Tokenizer Round-Trip and Contract Audit

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons WM4.1-WM4.2, Incident WM4.1).

## Situation

A policy writes robot actions as tokens. Between the recorded action and the moving arm there
are bins, bounds, stored statistics, a frame, and a rate. Each one can be wrong without an
error message. You will build the tokenizer, replay **ground-truth** actions through it, and
measure what each broken part of the contract does to the end point. No model is involved, so
any error you see belongs to the path and not to the policy.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/tokenizer.py`: bounds from training data, `encode`, `decode`, and a per-dimension
   `audit` with mean, max, and signed error and the clipping rate.
2. `starter/replay.py`: integrate deltas in the base frame or the hand frame, convert between
   the two, send the rows at another rate, and fit a gain and an offset between sent and
   received actions.

Provided, read it: `dataset.py` makes three synthetic datasets. `arm_a` is yours. `arm_a_second_site`
is the same arm with other operators. `arm_b` is another arm recorded at 5 Hz. Its docstring
holds the action contract: order, units, frame, and gripper convention.

The data are synthetic. The size of every error follows from the assumed speeds and jumps.

## BREAK

1. The experiment decodes with other statistics, runs the controller at 3 times the recorded
   rate, and reads base deltas as hand deltas. Predict the end-point error of each first.
2. Planted bug: `starter/bugged_adapter.py` is the deployment path of a checkpoint. It uses the
   255-bin layout from the README source trace. It checks its keys, and each action it returns
   is close to the one you sent. It is still wrong. Replay known actions and measure. Fix it in
   place. `tests/test_break.py` stays red until you do. This part does not need your other code.

## Coverage of the spec

| §06 item | Here | Left for a real dataset |
|---|---|---|
| Bound method, bin count | experiment, plus a sweep of outlier size | your dataset's real tails |
| Error and clipping per dimension | experiment | the same audit on a pinned public dataset |
| Wrong statistics | two other synthetic datasets | statistics stored with a real checkpoint |
| 3x rate, frame swap | experiment on 30 episodes | your robot driver's real convention |
| End-point error | open-loop integration | a robot or simulator with a controller |

For the public dataset, load its action rows into an array of shape (steps, 7) and call your
`fit_bounds` and `audit`. Take the rate from the timestamps, not from the paper.

## Run

```bash
cd 04-vision-language-action/labs/lab-a-action-tokenizer-audit
python -m pytest tests -q
python experiments/run_audit.py     # writes results/<stamp>-audit/
```

The experiment needs both starter modules. Run it before and after you repair the adapter.

## Submit

`report.md`, your `starter/` with the repaired adapter, and the `results/` directories you cite.
