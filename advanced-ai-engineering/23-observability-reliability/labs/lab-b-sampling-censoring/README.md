# LAB B — Sampling and Censoring Simulator

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 23.2, CLM-042).

## Situation

You keep only some traces. Errors are rare, so you keep every error you see and 1% of the
rest. Then you want the failure rate over everything that was **offered**. Meanwhile the
collector buffer can overflow, some spans arrive late, and some workers crash. When is
your corrected number still right, and can you tell from the telemetry that it is not?

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_sampling.py`. Predict the share of
windows with no sampled failure (head, p = 0.01, 40 failures), the naive tail bias, and for
each loss case whether the adjusted rate stays within two standard errors of truth.
Pay attention to the two eviction cases: same buffer, different failure pattern.

## What to build (`starter/sampling.py`)

Head visibility, a tail sampler with a finite buffer (exact order of operations is in the
docstring), the naive and weighted estimators, the ingress gap, and `estimate`, which
returns a point value only when it is identified and bounds otherwise.
`fixtures/traffic.py` (provided) makes the windows and is the ingress ledger.

## Coverage of §06

Variables: sample probability, rare-class rate, tail policy, buffer, late spans, crash
rate. Measures: visibility, bias, adjusted bias, evictions, ingress-terminal gap. It does
not run a real collector; a result here says nothing about a specific collector's limits.

## BREAK

1. With no eviction, check that the correction works. Then add eviction you cannot explain
   and show that the correction loses identification.
2. Find a setting where the eviction counter looks the same but the bias does not. What
   would you have to log to tell the two apart?
3. Change `p_success` and `fail_prob` yourself. How wide is the noise at 40 failures?

## Run

```bash
cd 23-observability-reliability/labs/lab-b-sampling-censoring
python -m pytest tests -q
python experiments/run_sampling.py         # results/<stamp>-sampling/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directory you cite.
