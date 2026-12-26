# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. All service times are simulated. There is no
`bugged_*.py` here; Lab B has one.

## Experiment 1: decode only, 8,192 tokens, seed 0

| Candidate | Ceilings (kv / bandwidth / scheduler) | Screen at cap 128 | Observed at cap 128 | Next limiter |
|---|---|---|---|---|
| MHA, 24 TB/s | 19 / 37 / 128 | kv | kv | none: kv from cap 64 on |
| GQA, 24 TB/s | 163 / 303 / 128 | scheduler | scheduler | kv at cap 160 |
| GQA, 12 TB/s | 163 / 124 / 128 | bandwidth | bandwidth | none within reach |

**Limiter hypothesis: held on this stream**, and mostly by construction, because the engine and the
screen share the bytes model. Two gaps are informative:

- KV fills at 158 running requests, not 163. The engine reserves prompt plus full output (8,448 tokens),
  while the screen counts the 8,192 retained on average.
- At 12 TB/s, cap 112 gives P95 TPOT 39.1 ms and cap 120 gives 40.9 ms. The predicted ceiling was 124. The
  2 ms of overhead per step takes the difference. The falsifier (within 40 ms above batch 124) did not trigger.

At 12 TB/s, cap 128, the replica finishes 6.4 requests per second and **none** is within 40 ms.
Throughput rises while goodput falls from 5.6 to 0.

## Experiment 2: mixed service, 6 seeds, target 30 successes per second

| Candidate | Goodput, 95% interval | Replicas | Cost per million | Saturates at |
|---|---|---|---|---|
| MHA | 2.00 [1.94, 2.07] | 16 to 15 | $3,556 to $3,333 | kv in 3 seeds, no clear signal in 3 |
| GQA | 5.23 [4.97, 5.50] | 7 to 6 | $1,556 to $1,333 | prefill |
| GQA, 12 TB/s | 4.25 [4.00, 4.50] | 8 to 7 | $1,778 to $1,556 | prefill |
| MoE, 60 GB/s | 2.70 [2.40, 3.01] | 13 to 10 | $5,778 to $4,444 | prefill |

**Goodput hypothesis: held.** GQA over MHA is 2.61, against 8 for KV bytes and 8.58 for capacity. Cost
falls by 2.3 at the conservative end.

**The limiter did not transfer.** On the mixed service GQA is limited neither by the scheduler cap nor by
HBM bandwidth. Goodput with one input relaxed, relative to the base (3 seeds):

| Relaxed | MHA | GQA |
|---|---|---|
| KV memory x1.5 | 1.32 | 1.00 |
| scheduler cap x2 | 1.00 | 1.00 |
| prefill budget x2 | 1.00 | 1.15 |
| HBM bandwidth x1.5 | 1.31 | 1.00 |
| compute x1.5 | 1.00 | 1.44 |

GQA is limited by the FLOPs of prefill, a term that the decode screen leaves out. A good report says that
the Lesson 24.3 screen is right inside its boundary and wrong as a statement about this service. For
MHA both memory and bandwidth help: faster steps release KV sooner. A limiter need not be a single resource.

"No clear signal" (`load`) for MHA means that chat already misses its 0.8 s TTFT while the queue is
blocked less than half of the time. The 0.5 in the rule is a convention.

## Experiment 3: switching bandwidth, 3 seeds, price ratio 2

The synthetic line of Lesson 24.6 gives 74.4 GB/s (99.3 at price ratio 2.4; at 1.6 the crossing is at
49.6, below the valid range, so the function returns its first point, 50).

| Scenario | GQA goodput | Needed from MoE | MoE at 30 / 60 / 100 / 200 / 400 GB/s | Switching point |
|---|---|---|---|---|
| base | 4.94 | 9.87 | 1.58 / 2.96 / 3.21 / 3.60 / 3.98 | none in range |
| prefill budget 2048 | 3.59 | 7.17 | 1.59 / 2.58 / 3.55 / 4.59 / 5.56 | none in range |
| 60% documents | 3.19 | 6.37 | 0.94 / 1.59 / 1.95 / 1.96 / 1.97 | none in range |
| 60% documents, budget 2048 | 1.97 | 3.94 | 0.94 / 1.59 / 1.96 / 2.26 / 2.97 | none in range |

**The 74 GB/s threshold did not reproduce**, at any price ratio from 1.6 to 2.4. That does not refute the
lesson: its line is synthetic, and the lesson says a real one comes from this sweep. It shows that the
threshold is a property of the goodput curve you feed in. With a budget of 512 tokens per step, prefill
limits both candidates equally, and the MoE replica cannot use its extra GPUs.

"None in range" means no crossing up to 400 GB/s *under these settings*. It does not mean that MoE is never
cheaper. Splitting prefill from decode, or a budget scaled to the replica, is a different candidate to test.

Dominance (margins: $100 per million, 1 ms P99 chat TPOT): GQA dominates in both 512-token
scenarios and with 60% documents at 2048. With budget 2048 and the base mix, the verdict is "none"
at 30, 200 and 400 GB/s: the MoE has the better P99 TPOT and GQA has the lower cost. So "GQA dominates" is
falsified as a general claim. Guardrails: prefill budget, document share, achieved all-to-all bandwidth, Gamma.

All costs assume that the quality gate passes. MHA has no trained weights, and in README section 08 the
MoE candidate fails the long-context slice, so its cost may not be reported for the full service.
