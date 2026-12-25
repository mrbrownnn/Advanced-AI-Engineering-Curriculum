# LAB C — Recovery, Replanning, and Reflection

**Hardware**: CPU
**Effort**: 3h (2.5h implementation, 0.5h analysis)

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 12.3 to 12.5).

## PREDICT gate

Fill `report.md` §1-2 and commit before you run `experiments/run_recovery_matrix.py`.
Predict per failure slice, not only for the total. Name one slice where you expect
classified recovery to be no better than blind retry.

## Situation

Tools fail in different ways, and some failures look like success. You build a recovery
controller that names the failure before it acts. Then you compare it with "just try
again", and you test whether an agent's opinion of its own work is worth its price.

## What to build (`starter/recovery.py`)

1. `classify`: outcome (and feedback, if any) to failure class.
2. `retry_wait` and `decide`: failure class plus context to the next move.
3. `run_recovery`: the loop that calls, classifies, decides and acts.
4. `admit_reflection`: may this lesson enter memory, and as what?

Read the docstring at the top of `fixtures/recovery_world.py` first: it lists every
action, and the tables `COST` and `SECONDS` price them. `fixtures/baselines.py` holds
the two baselines, no recovery and blind retry.

Feedback sources: `self` is a simulated reflection. It is always confident, flags 60%
of wrong results and 20% of correct ones, and costs a model call. `external` checks
rules and catches 90% of wrong results. `oracle` knows the truth and is an upper bound.
These rates are assumptions, so the experiment also sweeps the rates of `self`.

## BREAK

The faults cross explicit/implicit with transient/permanent, plus writes with an unknown
effect. The last workload has tasks worth 12000 micro-USD, close to the price of two or
three calls. Find out which policies lose money there, and say what rule you would add.

## Run

```bash
cd 12-agent-loop-engineering/labs/lab-c-classified-recovery
python -m pytest tests -q                       # your starter/
python experiments/run_recovery_matrix.py       # results/<stamp>-recovery-matrix/
```

`ver/USD` is verified successes per USD spent. `utility` is value minus cost, minus
twice the task value for every duplicate effect and every false success.

## Coverage of §06

Covered: explicitness, permanence, topology (one step or a chain, with or without an
alternative tool), recovery policy, feedback source, and all dependent variables. The
pooled result depends on the fault mix, which is equal weights here. Not covered: how
often a real model's reflection is right. To get that number, label 50 or more of your
own agent's results, ask the model to judge each, and put the measured hit and
false-alarm rates into the sweep.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
