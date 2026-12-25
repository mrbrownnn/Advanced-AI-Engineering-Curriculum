# LAB B — Calibration Under Controlled Shift

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 7.2).

**Artifact reuse:** the experiments of Labs C and D import your `starter/metrics.py`
(`auroc`, `brier`, `ece`). Keep those signatures stable.

## The situation

A model answers four-way questions and prints a confidence. It is too sure of itself. You
can fix that with one number, a temperature, fitted on held-out data. The fix looks great
on the test set. Then the prompt template changes, the traffic moves to another language,
some facts go out of date, and a new model version ships. Nobody refits the temperature.
You will measure which of these changes the fix survives.

`fixtures/make_logits.py` is the toy model. Read its docstring and the `SHIFTS` table. It
is a simulation: the size and direction of every shift are written there by hand.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_shift_matrix.py`. For each of the
five shifts, predict the sign of the Brier and NLL gain from the frozen temperature.

## What to build (`starter/`)

- `metrics.py`: Brier, NLL, reliability table, ECE, AUROC, and a bootstrap that resamples
  users. NLL must report infinity and name the items when a forecast was certain and wrong.
- `temperature.py`: safe softmax, class NLL, the temperature fit, sequence log-probability
  with and without length normalization, and a split that keeps each user in one part.

The Lesson 7.2 worked example and guided practice are test cases. Do them by hand first.

## MEASURE

`experiments/run_shift_matrix.py` fits T once, freezes it, and prints one block per test
set. It compares six signals: raw, scaled, self-reported (round numbers such as "100%
sure"), sequence probability (`seq_sum`), length-normalized sequence probability
(`seq_mean`), and a constant equal to the calibration accuracy. The gain line is raw minus
scaled, with a 95% interval over users. `raw.jsonl` holds the bins and counts of every
reliability table.

## BREAK

- Find two signals with almost the same ECE and very different utility.
- Find a test set where the scaled confidence looks acceptable overall and is wrong in
  opposite directions for the two languages.
- "The gain survived" and "the confidence is calibrated" are different claims. Find a shift
  where the first is true and the second is false.
- Edit one entry of `SHIFTS` so that your favorite conclusion reverses. What does that tell
  you about the generality of the result?

## What this package covers

- Covered: raw, temperature-scaled, self-reported and length-normalized confidence;
  prompt, domain, language, time and model-version shift; accuracy, Brier, NLL, ECE,
  AUROC, subgroups, risk at 50% coverage, utility, reliability tables.
- Optional, no code provided: a learned confidence, for example logistic regression on the
  logits. The experiment reserves a `fit` split of users for it. Train on `fit`, never on
  `cal` or `test`.
- You must do on a real model: collect logits or `P(True)` answers with pinned model,
  prompt and tokenizer revisions, label them, and rerun the same functions.
- You must do by reading: the source trace of `compute_transition_scores` at the revision
  pinned in README §05. `report.md` has the questions.
- Reliability is printed as a table. Plot it with any tool you like.

## Run

```bash
cd 07-model-behavior-uncertainty/labs/lab-b-calibration-under-shift
python -m pytest tests -q                     # your starter/
python experiments/run_shift_matrix.py        # results/<stamp>-shift-matrix/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), including the confidence definition (event,
population, construction), the shift matrix, the source-trace answers and your
recalibration trigger; your `starter/`; and the `results/` run directories you cite.
Results are append-only.
