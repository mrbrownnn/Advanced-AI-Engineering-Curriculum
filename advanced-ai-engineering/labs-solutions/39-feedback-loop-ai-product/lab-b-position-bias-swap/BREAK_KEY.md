# LAB B — Instructor key (synthetic simulator)

Open only after submitting the lab report. No planted code bug; BREAK is the sweeps.

## Reference results

Swap, 100 seeds, 20,000 impressions, 20% swap: p2/p1 0.670 (truth 0.667, coverage 0.95),
p3/p1 0.401 (truth 0.40, coverage 0.94). Flat examination: 1.007 (coverage 0.92) and
1.000 (0.96), compatible with 0.95 over 100 seeds. Naive CTR-by-slot ratio for rank 3 is
about 0.29 in the default world and 0.20 with a good ranker: it mixes quality into position.

Mean Kendall tau against true relevance, 40 worlds:

| setting | n=1,000 raw / IPS | n=5,000 | n=20,000 | n=100,000 |
|---|---|---|---|---|
| default ranker | 0.73 / 0.75 | 0.74 / 0.89 | 0.75 / 0.95 | 0.75 / 0.97 |
| good ranker (noise 0.02) | 0.90 / 0.80 | 0.94 / 0.91 | 0.94 / 0.96 | 0.94 / 0.98 |
| swap 2% | 0.71 / 0.68 | 0.72 / 0.78 | 0.73 / 0.87 | 0.73 / 0.95 |
| trust bias | 0.63 / 0.71 | 0.62 / 0.88 | 0.64 / 0.93 | 0.64 / 0.94 |

With 2% swap and 1,000 impressions, 13 of 40 runs had no selection in a slot, and the
mean ratio of the others was 0.58 against 0.40.

p3/p1 = 0.02, 5,000 impressions, 200 seeds (scores on the scale of p_1 * relevance):

| clip | mean abs bias | mean sd | RMSE |
|---|---:|---:|---:|
| none | 0.002 | 0.052 | 0.056 |
| 20 | 0.047 | 0.024 | 0.069 |
| 10 | 0.062 | 0.017 | 0.087 |
| 3 | 0.073 | 0.013 | 0.100 |

## Verdict on the hypothesis

- Ratio recovery holds under the position-based model, which the simulator assumes.
- "IPS ranks by quality where raw selection rate does not" is **not general**. With a good
  ranker raw CTR ranks better than IPS up to 5,000 impressions: position then agrees with
  quality, so the confounding helps the order and IPS only adds variance. With 2% swap and
  1,000 impressions IPS is also no better.
- Clipping lowers spread but raises RMSE here: bias outweighs the variance saved at this n.
- With trust bias the swap ratio (about 0.30) is no longer the examination ratio (0.40).
  IPS still ranks far better than raw but stops short of the no-trust value.

## Expected answers

- A swap compares the same drafts at two ranks; CTR by slot compares different drafts.
- Flat examination falsifies the estimator if intervals exclude 1 clearly more than 5%
  of the time.
