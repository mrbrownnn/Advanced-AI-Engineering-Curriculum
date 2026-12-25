# LAB D — Release Regression and Conformal Scope

**Hardware**: CPU
**Effort**: 6h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 7.5 and 7.6).

**Artifact reuse:** `experiments/run_release.py` imports `ece` and `brier` from your Lab B
`starter/metrics.py`. The tests and `run_conformal.py` do not need Lab B.

## The situation

Two teams bring you good news. Team one shipped a new release, and the dashboard went up by
six points. The automatic judge was upgraded in the same week. Team two filters long
answers with a conformal method and says "80% guaranteed". You must find out what is true
for each slice of users, and what the word "guaranteed" covers.

## PREDICT gate

Commit `report.md` §1-2 before running either experiment. Predict the realized coverage of
the frozen filter on four test sets (in-distribution, time shift, domain shift, retrieval
outage) and for the two languages. Predict which slice, if any, got worse in the release.

## What to build (`starter/`)

Part 1, about 2h: `conformal.py`, the Lesson 7.5 claim filter.
- `conformal_rank`, `nonconformity`, `conformal_threshold`, `filter_claims`.
- `gate_nonconformity`: an all-or-nothing gate with the same guarantee, for comparison.
- `binomial_ci`, `meets_target`, `coverage_report`: how to check coverage honestly.

The required conformal test maps to: (i) the hand-computed rank, threshold and tie tests;
(ii) `test_threshold_never_rises_with_alpha`; (iii) `test_marginal_coverage`; (iv) the
coverage table printed by `run_conformal.py`.

Part 2, about 4h: `regression.py`: paired deltas, the 2x2 of release and judge, a
diagnosis, and a gate with three verdicts. "Inconclusive" is one of them.

## How to read a coverage number

- **Many calibration draws** (`test_marginal_coverage`, simulation part of the experiment):
  every trial draws a new calibration set and a new test output. The guarantee is about this
  average. The observed count is binomial, so the check allows Monte Carlo noise and
  nothing more.
- **One frozen filter** (coverage table): its own true coverage is one draw, and it can sit
  below the target even when nothing is wrong. The last block of `run_conformal.py` shows
  how far. The binomial interval in the table covers test noise only. So an in-distribution
  value slightly under 0.80 does not refute the method.

## BREAK

1. Planted bug: `starter/bugged_claim_filter.py` is a small filter class. All its coverage
   checks are green, yet it has one real bug. Measure it before you read it closely: run
   many calibration draws, log what `fit` stored, and compare coverage, abstention and
   retained claims with your own `conformal.py`. Fix it in place. `tests/test_break.py`
   passes once it is gone.
2. Shift: under which test sets is the guarantee void *before* you look at the numbers?
   Look at the abstention rate and the retained fraction there. Would they alert you?
3. Judge: the `judge_v2` policies calibrate on labels from a lenient judge. The method is
   the same and in-distribution. Which event did they cover?
4. Run the release experiment on the null world ("nothing changed"). Which numbers on the
   dashboard still moved? How often does a small anchor suite reach no verdict?
5. A slice where no item changed gets an interval of width zero from `paired_delta`. With
   few items that is false confidence. Propose a rule for it.

## What this package covers

- Covered: release and evaluator revision, time and domain shift, retrieval outage, claim
  filter against abstention gate on the same splits; paired deltas, severity counts, ECE and
  Brier, marginal and slice coverage, retained fraction, abstention rate, power.
- Your report adds, by hand: the release manifest, the Conformal Filter Record (the
  experiment writes the ids, each `r_i`, `n`, `alpha`, `k` and `q_hat` to `raw.jsonl` and
  `result.yaml`), the assumption audit, the incident decision, and the rollback and
  recalibration criteria.
- You must do on a real system: two pinned releases, real anchor items with as-of dates, and
  blinded human adjudication. Here the "adjudicated" label is the simulator's truth, and the
  regression is planted in `fixtures/make_releases.py`. System cost is not simulated.

## Run

```bash
cd 07-model-behavior-uncertainty/labs/lab-d-release-regression-conformal
python -m pytest tests -q                     # your starter/
python experiments/run_conformal.py           # results/<stamp>-conformal/{raw.jsonl,result.yaml}
python experiments/run_release.py             # results/<stamp>-release/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), including the Conformal Filter Record and its
scope statement; your `starter/` with the fixed `bugged_claim_filter.py`; and the
`results/` run directories you cite. Results are append-only.
