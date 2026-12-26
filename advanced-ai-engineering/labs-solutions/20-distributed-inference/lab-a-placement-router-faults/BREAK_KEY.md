# LAB A — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.
All numbers are simulated (reference run, seeds 1-3 for routing, seed 5 for faults).

## Placement

70B, 400,000 tokens, 76.0 GiB: g_min 4, payload 63.11 GiB per GPU at TP4 (12.89 GiB left) and
31.56 GiB at TP8. With 13 GiB of headroom the answer changes to TP8. 32B, 200,000 tokens,
48.0 GiB: g_min 3, but 8 KV heads do not split over 3 ranks, so the smallest legal TP is 4.

## Routing: goodput in requests/s (p99 TTFT in s)

| Skew (top share) | Rate | Affinity | Bounded 1.5, slack 7000 | Least loaded |
|---|---|---|---|---|
| 0.0 (0.04) | 40 / 70 | 40.4 / 70.8 | 40.4 / 70.8 | 2.0 / 0.6 |
| 0.0 (0.04) | 100 | **100.8** (0.68) | **78.3** (2.56) | 0.5 |
| 0.6 | 100 | 100.1 (0.88) | 100.7 (0.75) | 0.5 |
| 1.2 | 100 | 50.7 (16.3) | 99.7 (0.90) | 1.4 |
| 1.8 | 70 | 26.3 (10.1) | 70.8 (0.64) | 70.8 (0.37) |
| 1.8 | 100 | 35.8 (39.6) | 100.6 (0.89) | 11.9 |

**Hypothesis, routing part: held for skewed traffic under load; not in general.**

- At skew 1.8 one replica gets 65% of 100 requests/s. It can serve 40 hits/s at most.
- At low load the policies tie. Nothing queues, so the bound is never used.
- Pure affinity wins the mean at skew 0 and 100 requests/s, but **the mean hides what happens**. By
  seed, affinity minus bounded is 0.0, 67.3 and 0.0. A separate run of 12 seeds gave a loss for
  the bounded policy in 2 of them (34.0 and 31.9 requests/s against about 101), and a tie within
  0.3 in the other 10.
- What the collapse looks like: hit rate falls from 0.996 to 0.89. A burst causes spills. Each spill
  is a miss of 175 ms instead of 25 ms, and it takes a slot in an 8-entry cache. The extra work keeps
  the load up, which causes more spills. The state feeds itself after the burst is over.
- The condition for a pure affinity win: every home stays below its own capacity (largest share
  0.29), load is high, a miss is expensive, and the cache has little spare room. On the same
  three seeds the collapse disappears with slack 14,000, with bound 3, or with a 24-entry cache.
  Accept any answer that gives per-seed results. Do not accept one mean over three seeds.
- Hit rate is 0.99 or more for pure affinity in every cell, also where its goodput collapses. It does not
  show the hotspot.
- Least loaded has the best p99 TTFT at skew 1.8 for rates 40 and 70. Its hit rate is 0.88
  because a few prefixes cover most of the traffic and fit in every cache.

## Faults: 32 GPUs, detection 2 s + reload 70 s

| Plan | Capacity lost, simulated / model | Straggler 1.2x, simulated / model | Goodput, no fault to fault | p99 TTFT (s) |
|---|---|---|---|---|
| 8 x TP4 | 0.125 / 0.125 | 0.0208 / 0.0208 | 39.9 to 39.7 | 0.18 to 0.19 |
| 4 x TP8 | 0.250 / 0.250 | 0.0417 / 0.0417 | 39.9 to 39.7 | 0.12 to 0.36 |
| 2 x TP8xPP2 | 0.500 / 0.500 | 0.0833 / 0.0833 | 39.9 to 16.3 | 0.10 to 18.0 |

**Hypothesis, fault part: held, but by construction.** Equal, independent replicas lose 1/R. The
simulator checks the bookkeeping, not the claim. What could have come out differently is the goodput
at equal demand. Demand is 60% of the smallest fleet rate, so one lost replica of 8 or 4 is absorbed and one
of 2 is not. Without a fault the larger groups have the better p99 TTFT, because one request
runs faster. That is the price of the small groups.

## Common wrong answers

- Using `if not r.alive` in place of the epoch check. It works until the replica returns before an old
  completion event arrives. Then the lost request seems to finish.
- The TTFT is reset after recovery. The client already saw the first token; the stall is TPOT.
- The cache survives the fault, so recovery looks cheaper than it is.
