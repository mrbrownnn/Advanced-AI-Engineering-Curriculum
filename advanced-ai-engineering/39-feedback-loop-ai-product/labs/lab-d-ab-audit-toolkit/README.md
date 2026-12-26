# LAB D — A/B Test Audit Toolkit

**Hardware**: CPU
**Effort**: 3.5h (2.5h build, 1h analysis). The Section 09 source trace is separate.

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 39.5, 39.6,
Incident 39.1).

## The situation

A team wants to ship a release because its A/B test "won". You build the checks that
decide whether the test can be read at all, how sensitive it was, and whether the thing
it measured is the thing that matters.

`fixtures/sim.py` produces experiments with faults you can switch on. Read its
docstrings first. All data are synthetic.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_audit.py`.

## What to build (`starter/abtest.py`)

SRM test and daily-look alarm, pooled-theta CUPED with a report of what was applied,
variance factor, sample size and power, delta-method ratio variance, cluster-level
comparison, effect by day, the release decision, overreliance, and the matched-latency
check. The docstrings are the contract. The effect-by-day "plot" is a list of numbers;
draw it with any tool you like.

## §06 variables

| §06 item | Where (`sim`) |
|---|---|
| arm loss rate | `experiment(loss=)`, `daily_counts(loss=)` |
| pre-period correlation, coverage, constant covariate | `experiment(rho=, coverage=, constant_covariate=)` |
| novelty decay | `novelty` |
| approval against quality (CLM-049) | `approval_trade` |
| shared-cache coupling (CLM-054) | `shared_cache(kappa=)` |
| trust panel (CLM-048), streaming design check (CLM-053) | `trust_panel`, `timings` |

The cache, novelty and sycophancy effects are written into the simulator. Finding them
shows that your estimator can see them. It is not evidence that your product has them.
Interference is a hypothesis (CLM-054): test it on your own system. The streaming part
only checks that two arms have matched end-to-end time. It says nothing about how
users perceive latency.

## BREAK

1. Make the treatment agree more and be right less. Watch approval and correctness.
2. Couple the arms through a shared cache. Compare the two randomization designs.
3. Make the covariate constant in a test that was sized for CUPED.
4. Look at a healthy test every day.

## Run

```bash
cd 39-feedback-loop-ai-product/labs/lab-d-ab-audit-toolkit
python -m pytest tests -q             # your starter/
python experiments/run_audit.py       # results/<stamp>-audit/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` run you cite.
