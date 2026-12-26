# LAB D — Calibrated Quality with Delayed Labels

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 23.5, CLM-041).

## Situation

A judge scores every response today. Humans adjudicate a few, later. Complaints trickle in
for weeks. You calibrated the judge once, on the first week, and want to report the true
good rate every week. Then the traffic changes, a new kind of failure appears that the
judge likes, and finally someone edits the rubric.

The judge is a simulated instrument. It is never truth. Neither is a drift or distance
score. No model is called.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_quality.py`. State for each week
whether the corrected rate stays within 0.02 of truth. Week mixes are printed in
`fixtures/stream.py`; reading them is allowed, and your prediction should use the formula.

## What to build (`starter/quality.py`)

Calibration (q1, q0), the correction with its refusal case, an interval that includes
calibration uncertainty, delay adjustment from a mature cohort, detector PPV, a time-aware
label join, and slice rates.

## Coverage of §06

Variables: failure mix, label delay, rubric version, calibration size. Measures: q0/q1,
raw/corrected/audited rate, interval coverage, slice errors, maturity. Not covered: real
judges, real annotators and annotator disagreement (adjudication is perfect here), and
prediction-powered inference.

## BREAK

The rubric change and the novel failure are in the data. For each: what moves, what does
not, and which **measurement** would have told you, without using `truth_good` on the whole
cohort? (You may use audited samples.) Then recalibrate and say what it repairs and what
it cannot.

## Run

```bash
cd 23-observability-reliability/labs/lab-d-delayed-labels
python -m pytest tests -q
python experiments/run_quality.py           # results/<stamp>-quality/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directory you cite.
