# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All times are simulated from assumed device numbers.

## Planted bug

`starter/bugged_rebalance.py`, `plan_copies`: `per_copy[e] /= copies[e]`. After the second copy the
running value is already divided, so the third copy divides calls/2 by 3 and gives calls/6
instead of calls/3. After n copies the planner believes in calls/n! per copy. It stops copying
the hottest expert too early, and it packs its copies as if they were light.

Fix: `per_copy[e] = calls[e] / copies[e]`.

Shortest route: `plan.expected_load.sum()` is smaller than `calls.sum()`. Load has vanished from
the plan. Comparing `per_copy * copies` with `calls` per expert then points to every expert with
three or more copies.

Measured Gamma at node limit 8, planned on one batch and measured on the next:

| Skew | No redundancy | Bugged: planned / measured | Fixed: planned / measured |
|---|---|---|---|
| 0.4 | 2.30 | 1.01 / 1.30 | 1.01 / 1.20 |
| 0.8 | 5.96 | 1.01 / 1.85 | 1.01 / 1.21 |
| 1.2 | 9.81 | 1.01 / 2.83 | 1.02 / 1.17 |
| 1.6 | 11.22 | 1.02 / 2.60 | 1.17 / 1.32 |

The bug still beats no redundancy, which is why nobody noticed.

## Hypothesis 1: network-dominated below a threshold. Held, with a lower threshold than the screen

8 nodes, 32 tokens per GPU, uniform experts, no overlap. Compute (base + expert) is 10.8 ms.

| Node limit | Screen threshold (k' = 9, Gamma = 1) | Simulated: network exceeds compute at |
|---|---|---|
| 8 | 33 GB/s | 20 GB/s and below (not at 30) |
| 4 | 33 GB/s | 10 GB/s and below (not at 20) |
| 2 | 33 GB/s | 10 GB/s and below (not at 20) |

The screen is too pessimistic here. It sends all 9 copies over the slow link. The simulator sends
4.65 (M=8), 3.48 (M=4) or 1.75 (M=2), because of deduplication, the free own node, and the local
shared expert. The simulator adds the fast tier, which the screen ignores.

The 15 ms budget: without overlap it is met only at M=2 and 200 GB/s. With perfect overlap it is met
from 20 GB/s (M=8 and M=4) or 10 GB/s (M=2). That a threshold exists follows from the model, since
the network term scales with 1/bandwidth. Where it lies is the result.

## Hypothesis 2: M=4 saves at least 2x over M=8. **Did not hold**

| Node limit | Slow copies per token (uniform) | Versus M=8 |
|---|---|---|
| 8 | 4.65 | 1 |
| 4 | 3.48 | 1.34x less |
| 2 | 1.75 | 2.66x less |

Lesson 24.4 Step 5 compares the maxima: 8 destination nodes against at most 4. Eight random
experts on 8 nodes touch only 8 x (1 - (7/8)^8) = 5.25 nodes on average, and one node in eight is
the source's own: 5.25 x 7/8 = 4.59. With M=4 almost every token uses all 4 nodes: 4 x 7/8 = 3.5.
So 2x is the worst-case ratio, not the mean ratio. Against routing *without* deduplication (6.98 copies)
M=4 does save 2.0x.

## BREAK: one hot expert

Node limit 2, 80 GB/s inter-node, no redundancy:

| Skew | Gamma | intra | expert | inter | TPOT |
|---|---|---|---|---|---|
| 0.0 | 1.15 | 2.2 ms | 3.4 ms | 1.1 ms | 15.4 ms |
| 0.8 | 6.55 | 11.4 ms | 10.7 ms | 2.2 ms | 33.1 ms |
| 1.6 | 12.03 | 21.0 ms | 19.7 ms | 3.4 ms | 52.8 ms |

"Node-limited routing is sufficient" is falsified. The largest term becomes the **intra-node** tier:
every relay sends to the same owner. The node limit acts on the slow tier only. Be precise about the
claim, though. The hot owner's compute grows almost as fast, so inter + intra stays slightly below
base + expert at 80 GB/s. The step is bound by the hot *device*, through its link and its FLOPs.

## Redundancy

At node limit 8 the fix brings TPOT back to 17.7 ms at skew 0.8 and 1.2. At node limit 2 it helps less:

| Skew, M=2, fixed planner | Planned Gamma | Measured Gamma | TPOT |
|---|---|---|---|
| 0.8 | 1.01 | 2.42 | 18.8 ms |
| 1.2 | 1.01 | 2.83 | 20.5 ms |
| 1.6 | 1.11 | 9.28 | 43.2 ms |

The planner assumes that all copies share the calls evenly. Under a node limit only the copies on
the token's allowed nodes can serve it, and moving copies changes which nodes the router prefers. A
device with the only local copy then receives far more than its share. Placement and routing have to be
planned together. At skew 1.6 and M=2 the bugged planner even measures better (6.56), by accident.
So use M=8, or `tests/test_break.py`, to judge the fix.

Cost without skew: a fifth expert per GPU raises weight reads, so `expert` goes from 3.41 to 4.26 ms and
TPOT from 16.7 to 17.7 ms. Redundancy is worth it only when Gamma is high.

## Dense comparison

At 32 sequences per GPU and 4,096 tokens the dense step bound is 20.4 ms. The MoE bound at 40 GB/s, M=4, is
18.3 ms. Do not call this a win. The dense number omits tensor-parallel all-reduce, the MoE number omits
latency and attention FLOPs, and the MoE cluster has 64 GPUs against 8.
