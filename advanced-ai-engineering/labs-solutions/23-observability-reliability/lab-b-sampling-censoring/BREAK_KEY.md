# LAB B — instructor key

No planted bug. BREAK is the set of loss cases in `experiments/run_sampling.py`.

## Observed reference results

30 windows of 10,000 requests per case; head sampling over 1,000 windows.

Head: predicted zero-observation fraction 0.669, observed 0.644 (Monte Carlo SE 0.015).

| Case | Truth | Naive | Adjusted | Adjusted bias ± SE | Gap / late | Truth inside bounds |
|---|---|---|---|---|---|---|
| clean | 0.414% | 29.5% | 0.422% | +0.008 ± 0.011 pp | 0 / 0 | identified |
| burst, same failure rate, eviction | 0.414% | 29.5% | 0.424% | +0.010 ± 0.014 pp | 1258 / 0 | 80% |
| burst with failures, eviction | 0.767% | 40.2% | 0.677% | -0.091 ± 0.020 pp | 1258 / 0 | 97% |
| burst with failures, no eviction | 0.767% | 43.9% | 0.786% | +0.018 ± 0.022 pp | 0 / 0 | identified |
| late spans, wait 3 s | 0.414% | 6.0% | 0.065% | -0.349 ± 0.012 pp | 0 / 35 | 37% |
| crash 0.2% | 0.602% | 29.6% | 0.423% | -0.179 ± 0.014 pp | 19 / 0 | 37% |

## Reading

The CLM-042 predictions held within Monte Carlo error for visibility, naive bias and the
clean correction. Weighting is **not** a remedy for loss:

- The two eviction cases show the same eviction counter (1258). One is unbiased, the other is
  not. The export data cannot tell them apart. To tell them apart you must log, at ingress,
  which requests were evicted and join their outcomes.
- Late spans bias the estimate with a zero eviction counter. Eviction is not the only loss.
- The bounds are not a confidence interval. They assume the observed part is estimated
  exactly, but it carries sampling noise. When every unseen item really is a failure (late
  spans, crashes), truth sits at the upper edge and noise pushes it outside often. A strong
  answer adds sampling uncertainty to the bounds.

Scope: independent eviction looked harmless because arrival order, not outcome, decided who
was evicted. That follows from this FIFO model.
