# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All times are simulated.

## Planted bug

`starter/bugged_report.py` adds the overlap of each collective with every kernel separately.
Two kernels that run at the same moment on two streams are counted twice (Lesson 26.4: concurrent
intervals must be unioned). The cap at the length of the collective hides it: a collective that is
fully covered looks right, and the result never passes 100%.

It is wrong only when a collective is partly uncovered AND kernels overlap each other beside it.
Smallest example: compute (0, 4) and (0, 4), one collective (0, 8). Reported 8 ms, right 4 ms.

| Trace (contention 1.2) | Reported overlap | Right overlap |
|---|---|---|
| 8 buckets | 75.0% | 75.0% |
| 4 buckets (the fixture) | 65.2% | 57.6% |
| 2 buckets | 50.0% | 27.3% |

Fix: intersect the union of the collectives with the union of the kernels (`hidden_time`).

## Plans in six worlds (96 plans each)

| World | Least communication: comm / step | Fastest: comm / step | Kendall tau |
|---|---|---|---|
| calm (control) | dp8 pp8 b1: 0.026 / 2.904 s | dp64 b16: 0.142 / 2.064 s | 0.33 |
| slow links between nodes | dp8 pp8 b1: 0.102 / 2.998 s | dp16 tp2 pp2 b16: 0.445 / 2.497 s | 0.68 |
| slow last stage | dp8 pp8 b1: 0.026 / 3.395 s | dp64 b16: 0.142 / 2.064 s | 0.22 |
| late parameter | dp8 pp8 b1: 0.026 / 2.904 s | dp64 b16: 0.142 / 2.069 s | 0.33 |
| costly launch (2 ms per step) | dp8 pp8 b1: 0.118 / 3.012 s | dp32 pp2 b1: 0.225 / 2.350 s | 0.89 |
| slow links, slow stage, late parameter | dp8 pp8 b1: 0.102 / 3.428 s | dp32 tp2 b16: 0.732 / 2.655 s | 0.54 |

**Hypothesis: half right.** The two rankings do pick different plans in every troubled world, so the
falsifier did not trigger. But they also differ in the calm control. The hypothesis says the
difference appears *when* trouble is introduced, and that part is not supported. In the calm
world the pipeline bubble is enough: eight stages with m = 16 are idle for 30% of the time and
communicate very little. Slow links even bring the two rankings closer (tau 0.68), because
communication then decides more of the step.

Bucket count alone, with the mesh fixed: one bucket always has the least communication, and
16 buckets are fastest in 30 of 30 meshes. With a costly launch the two rules agree in 12 of 30.
`compose.py` ignores memory: dp64 without TP or PP would hold the whole model on every rank.

## Break results

- One of 8 stages 25% slower: idle share 30.4% -> 38.9% at m = 16, and 9.9% -> 24.1% at m = 64.
  A larger m removes the bubble but not the imbalance.
- dp8 tp8, slow links, 4 buckets: TP inside the node 3.29 s per step (1.26 s in TP collectives);
  TP across nodes 11.91 s (9.91 s in TP collectives).
- Layer 7 moved to the last bucket: communication stays 116 ms, the step goes from 180.3 to
  192.8 ms. Buckets get ready later and the tail grows from 29 to 40 ms.

## Trace: prediction and remeasurement

| Buckets | Sum of collectives | Predicted step | Step | Exposed, total | Tail |
|---|---|---|---|---|---|
| 8 | 128 ms | 164 ms | 169.0 ms | 32 ms | 16 ms |
| 4 | 116 ms | 174 ms | 180.3 ms | 49 ms | 29 ms |
| 2 | 110 ms | 200 ms | 205.0 ms | 80 ms | 55 ms |
| 1 | 107 ms | 252 ms | 252.0 ms | 107 ms | 107 ms |

The sum and the step rank these four in opposite order. The prediction is always too low or
equal: it assumes collectives cost compute nothing, but kernels run up to 14% longer beside them.
The ranking still held. In the fixture bucket 1 has 20.2 ms exposed in the middle of the step. The
host stalls there before layer 3, and rebucketing does not remove a host stall. Bucket 3 gates the
optimizer.

## Context and expert parallelism (arithmetic)

- 8 ranks, 10 ms per block: the ring takes 80 ms for transfers up to 10 ms, and 150 ms at 20 ms.
  Gathering first takes 87, 115, 150, and 220 ms for 1, 5, 10, and 20 ms. This model never lets
  gathering win. Its reason in Lesson 26.3 is mask flexibility, which is not a time term.
- 64 experts with popularity 1/rank: the slowest rank has 2.41x the mean load on 8 ranks and
  13.49x on 64 ranks. Several experts per rank average out the skew. Even without skew,
  64 ranks show 1.07x from sampling noise.
