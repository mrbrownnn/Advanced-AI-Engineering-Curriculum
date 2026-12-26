# LAB C — instructor key

## Planted bug: `starter/bugged_semantic_cache.py`

`lookup` sets `created_s = now` on the entry it serves. A refreshed TTL is right
for a provider prefix cache, where an identical prefix stays correct. For a reused
answer the TTL bounds the **age of the answer**, so refreshing on hit lets a popular
entry live forever and serve stale answers. Fix: delete that assignment.

How to find it: record when each served answer was generated and plot the maximum
age; or plot `stale_hits` over time against the TTL.

## Observed reference results (TTL 1800 s, paired share 0.2, synthetic)

| threshold | hit share fixed / bugged | success fixed / bugged | stale hits fixed / bugged |
|---|---|---|---|
| 0.89 | 0.554 / 0.480 (at 0.90) | 0.818 / 0.763 | 476 / 709 (at 0.90) |
| 0.85 | 0.741 / 0.920 | 0.777 / 0.284 | 622 / 2752 |
| 0.80 | 0.762 / 0.940 | 0.731 / 0.232 | 615 / 2774 |

(The first row compares fixed 0.89 with bugged 0.90.) The bug makes the cache look
better on hit share and cost while success collapses.

## Prefix results

- Dynamic-first, new value per request: hit share 0.000, cost 1.22x uncached,
  simulated TTFT 314 ms. Stable-first: 0.996, 0.215x, 130 ms.
- Field changing every 60 s: 0.371. Every hour: 0.981. Every day: 0.995.
- Stable-first, mean gap 60/300/600/1800 s with TTL 300 s: 0.996/0.653/0.383/0.147
  (model 0.993/0.632/0.393/0.154). At 1800 s the cache costs more than none.
- 512-token prefix below the 1024 minimum: 0.000.

## Hypothesis

It holds for a per-request field. It is **false** as a general statement about "a
dynamic field": a field that changes hourly or daily leaves the hit share near 1,
because most requests share its value. The per-request result follows directly
from exact matching; say so rather than presenting it as a discovery. The part
worth measuring is how long the value stays unchanged relative to the request gap.

## Semantic results (success floor 0.88 on the Wilson lower bound)

- TTL 1800 s: hit-heavy thresholds (0.89 and below) are all infeasible, mostly from
  stale hits. TTL 300 s: paired share 0.2, threshold 0.85 is feasible (LCB 0.899,
  CPS 0.004404 against 0.006471 with no cache).
- Shift to paired share 0.7 at TTL 300, threshold 0.80: wrong-intent hits go from
  119 to 721 and success from 0.885 to 0.750.
- The cheapest rows are infeasible. Overall success is not enough: at TTL 300,
  threshold 0.80, hits succeed 0.81 and misses 0.93.

## Limits

One seed, random-vector "embeddings", answers that change on a fixed period. The
numbers show mechanisms, not any real cache's error rate.
