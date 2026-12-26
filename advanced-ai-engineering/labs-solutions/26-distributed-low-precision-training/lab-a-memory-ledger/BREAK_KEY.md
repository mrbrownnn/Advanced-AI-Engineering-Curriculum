# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_checkpoint.py` stores the random state *after* the first forward pass. The
replay then draws a different dropout mask, so it computes the gradient of a different function
(Lesson 26.2: the replay needs the RNG state of the original pass). Fix: save the state before
running `fn`.

Why it hides: the forward output is unchanged, saved bytes are unchanged, and with dropout 0 the
gradients are exact. One layer, one seed, all gradients joined into one vector:

| Policy | Dropout | Relative L2 error | Cosine to the right gradient |
|---|---|---|---|
| selective / full | 0 | 0 / 0 | 1 / 1 |
| selective / full | 0.05 | 0.050 / 0.256 | 0.999 / 0.967 |
| selective / full | 0.1 | 0.068 / 0.401 | 0.998 / 0.918 |
| selective / full | 0.2 | 0.103 / 0.537 | 0.995 / 0.852 |

The direction is still roughly right, so training would go on, only worse. Shortest route:
compare gradients with `policy="none"` at dropout 0 and then at dropout 0.2.

## Reference results: simulated boundary (168 plans, 2.72B parameters)

Error is |log2(predicted longest sequence / true longest sequence)|. "Wrong calls" counts plans
whose fit at s = 8192 was called wrongly.

| Predictor | 80 GB median / max error | wrong calls | 16 GB median / max error | wrong calls |
|---|---|---|---|---|
| state only | 2.96 / 6.68 | 56 | 4.91 / 9.00 | 115 |
| state + fitted constant | n/a | 64 | n/a | 83 |
| full ledger without gather | 0.00 / 0.11 | 0 | 0.04 / 1.00 | 10 |
| full ledger | 0.00 / 0.08 | 0 | 0.02 / 1.00 | 4 |

**Hypothesis: held in this simulation, mostly by construction.** The trace and the ledger share
the activation formulas, and state bytes do not depend on sequence length at all. Three results
are not built in:

- The constant is the fairer rival. It still fails, and it errs in both directions at 80 GB
  (36 of its 64 errors say "fits" for a plan that runs out of memory).
- At 80 GB the gather term changes no fit call. The hypothesis names it first, but here
  activations decide. At 16 GB it removes 6 of 10 wrong calls.
- The ledger's own errors are all on the unsafe side: it said "fits" 4 times and was wrong.

## Residuals (trace minus ledger, s = 8192, policy full, TP 1)

The README ledger has no term for the full gradient that exists until reduce-scatter ends.

| Groups | zero2 | zero3 |
|---|---|---|
| 1 layer each | +0.23 GB | +0.23 GB |
| 4 layers each | +0.91 GB | +0.91 GB |
| 12 layers in the last group | +2.72 GB | +2.72 GB |
| 12 layers in the first group | +2.11 GB | +2.11 GB |

The last group runs first in backward, when all activations are alive. The first group runs
last, when half of them (0.60 GB) are gone. Adding "2 bytes x largest group" as a gradient term
removes the residual, and then predicts 0.60 GB too much for an inflated first group.
DDP and zero1 have residual 0, because their gradients are already counted as resident.

FSDP1 and FSDP2 differ only in padding here, which is invisible at 0.01 GB. That is a result of
the lab's model and not a claim about the two implementations.

## Longest sequence, zero3, 1 layer per group, 80 GB, TP 1

| Policy | 1 in flight | 4 in flight |
|---|---|---|
| none | 4608 | 2048 |
| selective | 16896 | 7168 |
| full | 24320 | 22528 (ledger: 22784) |

Full recomputation keeps little per microbatch, so in-flight depth hardly matters. Its peak is
the one layer being replayed: 8.91 GB of 12.05 GB at s = 8192. Selective recomputation loses more
than half its reach. Replay at s = 8192: 1.98e13 FLOPs selective, 6.43e13 full.

## Real saved bytes (float32 layer, h = 64, 4 heads, CPU)

| s | none | selective removes | full removes |
|---|---|---|---|
| 32 | 0.139 MB | 35% | 94% |
| 128 | 1.147 MB | 69% | 97% |
| 512 | 14.03 MB | 90% | 99% |
| 1024 | 53.2 MB | 95% | 99.5% |

The shape transfers: one linear term and one quadratic term. The constants do not. The linear
part is 0.65 of the formula, and the total is 0.77 to 1.15 of it. Full recomputation matches exactly,
because it keeps one input. Exact bytes can change with the PyTorch version.
