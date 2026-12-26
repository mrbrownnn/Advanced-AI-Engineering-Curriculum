# LAB A — Feedback Ledger and Nonresponse Correction

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 39.1, 39.2).

## The situation

Your product shows answers. Some users press thumbs-up or thumbs-down. The dashboard
reports "share of thumbs that are up". You suspect the number says more about who
presses the button than about quality.

`fixtures/sim.py` is a synthetic product where the truth is known: each exposure is
satisfying or not, and each kind of user presses with its own probability. A random
slice of exposures is also asked "did this help?" (the prompted arm). Not everyone
asked answers. Read the docstring at the top of `sim.py` first. All data are synthetic.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_nonresponse.py`.

## What to build (`starter/`)

- `ledger.py`: join feedback events to the exposure log (late arrival, redelivery,
  changed votes), the Lesson 39.1 rates, the fraction missing at window close, and the
  regenerate gap inside one stratum.
- `estimator.py`: naive share, propensities `r_u`, `r_d` from the arm, the Lesson 39.2
  IPW share, the exposure-weighted estimate over strata, and a bootstrap interval.

## §06 variables

| §06 item | Where |
|---|---|
| `r_u`, `r_d`, strata | `Config.r_up`, `r_down`, `weight`, `s` |
| UI prominence, arm fraction, ingestion delay | `prominence`, `prompt_fraction`, `mean_delay_h` |
| naive share, per-exposure rates, IPW and interval, bias, missing fraction | experiment output |
| propensity depends on unseen quality (CLM-056) | `gamma` (and `prompt_answer`) |
| regenerate as exploration (CLM-050) | the "creative" stratum |

The independence of regenerate from satisfaction in "creative" is put there by the
simulator. It shows what a validation study looks like. It says nothing about real users.
You must do a real validation study, with adjudicated answers from your own product,
before you trust any of these signals. No real users are involved in this lab.

## BREAK

Raise `gamma`: among bad answers, a hidden "severe" half now votes and answers the
prompt more often. No column in the data shows severity. Find how large `gamma` must be
before the estimate misses your margin. Then change one other setting of the arm and see
whether the bias stays. Explain what you observe.

## Run

```bash
cd 39-feedback-loop-ai-product/labs/lab-a-feedback-ledger-nonresponse
python -m pytest tests -q                  # your starter/
python experiments/run_nonresponse.py      # results/<stamp>-nonresponse/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` run you cite.
