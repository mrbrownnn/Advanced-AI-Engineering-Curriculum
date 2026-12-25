# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. The BREAK is the gameable metric and holdout
reuse; there is no planted-code bug. All numbers are from the synthetic prompt world.

## Observed reference results (`run_optimizer.py`, 150 runs per cell)

Gap = best validation score - confirmation score (600 fresh items).

| cell | gap | toy | confirm diff vs carried | carry-over better |
|---|---:|---:|---:|---:|
| equal, K=5, m=100 | .053 | .050 | -.003 | 52% |
| equal, K=30, m=400 | .041 | .044 | -.001 | 53% |
| shared 0.0 | .045 | .044 | -.001 | 51% |
| shared 0.8 | .031 | .044 | -.001 | 48% |
| unequal quality | .017 | .044 | +.047 | 4% |
| unequal, adaptive | .014 | .044 | +.162 | 1% |
| unequal, shifted population | .054 | .044 | +.009 | 41% |
| unequal, gamed metric | .183 | .044 | -.025 | 75% |

Confirmation reuse over 8 rounds: optimism +2.3 pp on the reused sample, -0.1 pp on a
fresh one.

## Reading the hypothesis

The toy predicts the equal-quality, weakly correlated cells well. Equal-quality results
match by construction of the world, so they check the code, not reality. It overshoots
with strong correlation and with unequal candidates, and says nothing about shift or a
gamed grader. With the gamed metric the carried-over prompt is usually better: evidence
against "re-optimization beats carry-over" (CLM-016) for that setup.

The adaptive gain (+.162) comes from a hill-climb in a world where small quality steps
accumulate. Do not read it as a property of real optimizers. With equal quality,
adaptivity changes nothing here by construction.

## Expected answers

- The shifted gap mixes selection bias and population shift; one number cannot separate
  them. Run same and shifted confirmation on separate fresh items.
- 30 candidates are not one look: each use of confirmation to choose turns it into
  validation data.
- `call_ledger` omits proposal-model calls, retries, cache hits and tool calls.
- Source trace: see Lesson 17.4 for the split rule (last `min(1000, max(1,
  int(0.8*len(trainset))))` as validation), default-program evaluation, full-evaluation
  promotion, bootstrap filtering and `failure_score`. Anything beyond that: verify at
  the pinned commit.
