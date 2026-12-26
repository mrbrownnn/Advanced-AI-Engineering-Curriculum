# LAB D — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_claim_filter.py`, in `fit`: outputs without a false claim have no "worst
false score", so the code drops them before ranking. They should enter as -infinity. The
class then calibrates only on outputs that contain an error. Its guarantee is about that
harder population, so the threshold is too high.

- Why the coverage checks stay green: the error is on the safe side. The guarantee is a
  lower bound, and higher coverage never violates it.
- How to find it: 24 calibration outputs, 3,000 draws. At alpha = 0.2 coverage is 0.887,
  while the rank argument gives 20/25 = 0.800. At alpha = 0.5 it is 0.679 against 0.520.
  The stored `k` is also smaller than ceil((n + 1)(1 - alpha)) for the n that was passed in.
- What it costs, 499 calibration outputs (146 have no false claim), alpha = 0.2:

| | k | q_hat | coverage | abstention | retained claims |
|---|---|---|---|---|---|
| planted | 284 | 0.685 | 0.858 | 0.428 | 0.310 |
| fixed | 400 | 0.614 | 0.802 | 0.339 | 0.392 |

- Fix: map a missing score to `-math.inf` and keep it in the sorted list.
- The test compares with k/(n + 1) exactly. That holds when the scores near the threshold
  have no ties, which is why the test does not round scores. With ties, coverage may be higher.

## Conformal reference run (simulation, alpha = 0.2, n = 499, k = 400, q_hat = 0.614)

2,000 test outputs per set; 95% binomial interval with the threshold held fixed.

| test set | coverage | en | vi | abstention | retained |
|---|---|---|---|---|---|
| in-distribution | 0.802 [0.784, 0.819] | 0.844 | 0.680 | 0.339 | 0.392 |
| time shift | 0.696 [0.675, 0.716] | 0.721 | 0.624 | 0.352 | 0.379 |
| domain shift | 0.483 [0.461, 0.505] | 0.480 | 0.491 | 0.334 | 0.384 |
| retrieval outage | 0.674 [0.653, 0.695] | 0.705 | 0.575 | 0.344 | 0.379 |

- The marginal guarantee holds in-distribution, and `vi` still gets 0.680. This is not a
  bug. The guarantee never promised a rate per slice.
- Under every shift the guarantee is void before any number is read, because calibration
  and test outputs are no longer exchangeable. Abstention and retained fraction hardly
  move, so they raise no alarm. Only fresh labels show the failure.
- Fresh-calibration simulation, 4,000 trials: 0.836 (n = 9, alpha 0.2) and 0.926 (n = 49,
  alpha 0.1) in-distribution; 0.548 and 0.711 after the domain shift. The Lesson 7.5
  generator differs a little, and its published numbers are close.
- One frozen filter: over 200 calibration sets of 499 outputs, true coverage has mean 0.803
  and a 5-95% range of 0.774 to 0.831. 42.5% of the filters are below 0.80. With 49 outputs
  the range is 0.702 to 0.884.
- Filter against gate, in-distribution: coverage 0.802 and 0.817, retained claims 0.392 and
  0.313, abstention 0.339 and 0.604. The filter delivers more. The gate never cuts a
  document into fragments.
- Lenient judge labels (`judge_v2`): the threshold drops to 0.475 and true coverage to
  0.704. The covered event became "the judge accepts every kept claim". Retained claims
  rise to 0.532, so the worse system looks more helpful.

## Release reference run (simulation, 3,000 matched items, seed 17)

| slice | dashboard | old judge fixed | new judge fixed | adjudicated [95%] | diagnosis | gate |
|---|---|---|---|---|---|---|
| overall | +0.064 | -0.011 | -0.002 | -0.004 [-0.017, +0.010] | evaluator | pass |
| vi/dated | -0.088 | -0.197 | -0.166 | -0.200 [-0.254, -0.146] | both | block |

The other three slices pass. The new release has the lower ECE overall (adjudicated 0.023
against 0.096), while on `vi/dated` it is worse (0.200 against 0.083). High-severity wrong
answers rise from 231 to 278.

- **Null world.** With no change in the model, the dashboard still rises by 0.061. All of
  that comes from the judge.
- **Outage.** Both dated slices fall by more than 0.3 with the same model. "Model" in
  `diagnose` therefore means "the outputs changed". Replay with retrieval frozen before
  you blame the weights.
- **Power, slice vi/dated, 200 repeats.** The planted regression is blocked in 0.305, 0.720
  and 1.000 of suites with 300, 1,000 and 3,000 items. With nothing changed, the verdict is
  still "inconclusive" in 0.415 of the largest suites. No null suite was blocked.
- **Zero-width interval.** Tiny slices can have no changed item, so the interval has width
  zero and the slice passes. That explains part of the 0.175 passes at 300 items. A good
  rule sets a minimum number of items, or uses an exact method, before a pass is allowed.

## Did the hypothesis hold?

Yes, twice: a slice regression and a slice coverage failure that the aggregate does not
localize. Both were planted, so finding them shows that the analysis works, not that real
releases behave this way. The result that could have gone wrong is power: at 300 items the
same analysis misses the planted regression in about 70% of suites.
