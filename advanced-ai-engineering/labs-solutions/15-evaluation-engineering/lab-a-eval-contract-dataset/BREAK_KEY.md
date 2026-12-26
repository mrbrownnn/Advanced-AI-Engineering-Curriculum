# LAB A key (instructor)

No planted-bug file. BREAK is the fault injection in `worlda.inject` plus the learner
breaking their own code.

## Observed reference results (synthetic; `experiments/run_coverage.py`)

100 seeds per scenario:

| Measure | stressed | control |
|---|---:|---:|
| Naive and contract disagree on sign | 0.14 | 0.04 |
| Wrong sign, naive / contract | 0.30 / 0.22 | 0.24 / 0.22 |
| Mean absolute error, naive / contract | 0.033 / 0.033 | 0.027 / 0.027 |
| 95% interval coverage, naive / contract | 0.89 / 0.95 | 0.98 / 0.98 |
| Width, contract / naive | 1.22 | 0.98 |

The hypothesis **held** for uncertainty and ranking: some rankings change and the
contract interval is wider with coverage near nominal. It did **not** hold for point
error: weighting did not reduce the mean absolute error on this generator. Weighting
removes the sampling bias but adds variance from small cells. A learner who reports
"the contract estimate is closer to truth" has not looked at their own numbers.

Fault shifts (mean over 20 seeds, naive / contract): duplicates, near-duplicates,
stale, leakage 0.105 / 0.000; post-result exclusion 0.118 / 0.000; heavy user
0.105 / 0.005. The naive sizes follow from the injector (40 rows chosen to flatter B),
so they are not a finding. The finding is which controls remove them. The heavy-user
residue remains because the cap keeps up to five rows of that user.

## Expected answers

- Unit is the user: rows of one user share B's per-user shift.
- Cells are a partition; tags L and N are not. Lesson 15.2 Example A: 0.70, 0.75, 0.625,
  0.765.
- The manifest cannot catch paraphrased duplicates, tuning on the dev split, a leaked
  answer written in other words, or wrong target shares.
- Dropping rows with no outcome is a post-hoc selection, not cleaning.
