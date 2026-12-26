# Lab C answer key

## Planted bug (`bugged_pipeline.py`)

**Bug.** The runner memoises verifier verdicts under `(task_id, wrong, error_type)`. The
stage number is missing. One verdict is reused for every later stage of the task with the
same kind of output.

**Why it is wrong.** A verifier that misses one error now misses every error of that type in
the task, and one that catches one catches them all. Stage outcomes are no longer
independent, so `p_eff^k` does not apply. Each stage's catch rate still looks right, because
it is right on average.

**How to find it.** Zero correlation, k=10, p=0.85, v=0.7, 8,000 tasks:

| | success | formula | per-error catch | verifier calls | outputs "checked" |
|---|---:|---:|---:|---:|---:|
| bugged | 0.708 | 0.631 | 0.701 | 16,478 | 80,000 |
| fixed | matches the formula within 4 standard errors | 0.631 | about 0.70 | 80,000 | 80,000 |

At correlation 0.6 the bugged runner gives 0.374 against 0.319. The bug makes the verifier
look better than it is. **Fix:** ask the verifier for every output.

## Observed (reference, 3,000 tasks per cell, simulation)

k=10, p=0.85:

| verifier | success | independence prediction | natural catch | planted catch | implied rho |
|---|---:|---:|---:|---:|---:|
| none | 0.202 | 0.197 | | | |
| same context | 0.324 | 0.631 | 0.272 | 0.695 | 0.61 |
| different context | 0.503 | 0.631 | 0.552 | 0.695 | 0.20 |
| deterministic | 0.394 | 0.389 (v = field share) | 0.393 | 0.385 | -0.02 |

Same context, injected rho 0 / 0.3 / 0.6 / 0.9: success 0.635 / 0.454 / 0.324 / 0.233.

Amplification against a single agent with success 0.6 and 0.4 errors per task: with no
verifier at k=10, p=0.85, task-level 2.00 and trace-level 3.73. The verifiers change the
task-level figure a lot (1.24 to 1.69) and leave the trace-level one at 3.73, because a
caught error is still in the trace.

Coder agreement (first against last failing stage, same context, retry success 0.7):
92% raw, kappa 0.53. Raw agreement overstates it because one label dominates.

## Hypothesis: conditional

- "Same context catches less than deterministic": held at field share 0.4 (0.27 vs 0.39) and
  0.7. False at field share 0.1 (0.10) and 0.25 (0.25), where the check sees too little.
- "Success falls below the independence prediction": held for injected rho 0.3 and above.
  False with easy and hard tasks (spread 0.9): at rho 0.05 success is 0.655 against 0.631.
  Clustering errors in hard tasks raises all-stages success and can hide correlation.
- At rho 0 the measurements match `p_eff^k`, so the harness passes the control.

## By construction

That the same-context verifier catches less than the different-context one follows from
`rho_same > rho_diff`. The implied rho recovers the injected value because planted errors
were defined to have no blind spot. On a real system that is an assumption to test.
