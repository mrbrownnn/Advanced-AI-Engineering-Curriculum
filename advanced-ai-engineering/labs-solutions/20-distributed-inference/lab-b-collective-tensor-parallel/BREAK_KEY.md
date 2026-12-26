# LAB B — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.

## Measured reference results

**Measured on local CPU processes: 10-core Apple laptop, macOS, Python 3.12, torch 2.16.0, Gloo,
one thread per rank, float32. Other jobs ran at the same time (load average 6 to 15). These are
not GPU interconnect numbers, and yours will differ.** Three launches with 2 ranks:

| Launch | alpha | B_bus | 256 KiB / alpha | 1 MiB / alpha | 64 MiB |
|---|---|---|---|---|---|
| 1 | 220 us | 3.53 GB/s | 1.61 | 2.69 | 19.1 ms |
| 2 | 233 us | 2.33 GB/s | 2.10 | 3.88 | 31.3 ms |
| 3 | 156 us | 3.27 GB/s | 1.91 | 2.53 | 22.5 ms |

Communication in one step, 8 all-reduces of 256 KiB (slowest rank, median of 12 steps):

| Launch | Predicted from the fit | Aligned (error of the prediction) | Plain (error) | Speedup on 2 ranks |
|---|---|---|---|---|
| 1 | 2.36 ms | 3.58 ms (-34%) | 9.34 ms (-75%) | 1.22 |
| 2 | 2.77 ms | 4.87 ms (-43%) | 16.45 ms (-83%) | 0.73 |
| 3 | 1.89 ms | 15.85 ms (-88%) | 22.07 ms (-91%) | 0.97 |

Two launches with 4 ranks: alpha 620 and 590 us, B_bus 1.74 and 1.79 GB/s, speedup 0.86 and 0.74.
Parity in float32: largest absolute error 2.8e-5, relative 2.3e-6. Threads in float64 agree to 1e-10.

## Hypothesis: mostly failed on this setup

- **"Within 2x of alpha at decode sizes"**: true at 16 and 64 KiB. Borderline at 256 KiB (1.6 to 2.1).
  False at 1 MiB, the message size of the README example (2.5 to 3.9). With alpha 200 us and
  3 GB/s, the two terms are equal near 0.6 MB. On the README intra-node link they are equal at
  2 MB. "Decode-sized messages are latency-bound" is a statement about a link, not about decode.
- **"Prediction within 30%"**: false in all three launches for the plain step, by a wide margin.
  The aligned step is close to the threshold in launches 1 and 2 (-34%, -43%) and far off in launch 3.
- Two separate causes. First, waiting: in the plain step a rank that arrives early waits inside the
  call. The sweep aligned the ranks, so the fit has no term for this. Second, fit error: the
  model is a straight line and the 256 KiB point lies 17-29% above it. Predicting from the direct
  256 KiB timing removes this part (2.84 ms against 3.58 ms in launch 1).
- The unit is the launch, not the repetition. B_bus moves by 50% between launches while the
  repetitions inside one launch look stable.

A learner on an idle machine may see the aligned prediction pass. Check that the claim names the
mode, the size, and the number of launches.

## Bias on every rank

The error is exactly (n - 1) * bias: one bias for n = 2 and three for n = 4. The output has the
right shape and plausible values. Only a parity test shows it. A useless all-gather after each
column-parallel layer does not hurt parity when the next layer slices again. The
communication log shows it.

## Link grid (derived from assumed inputs)

TP4 in one node: 18.66 ms per step, two replicas 6,860 tokens/s. Cross-node TP8 matches the step time when one
all-reduce takes at most 69.7 us, for example alpha 15 us with 40 GB/s, or 40 us with 100 GB/s.
To match the token rate it must take at most 11.4 us. No cell in the grid does this, not even
alpha 5 us with 200 GB/s (6,552 tokens/s). In this model CLM-026 is about throughput. A fast link can beat
TP4 replicas on latency.

## Source trace (limited to what the module README records at the pinned commit)

1. Column: only when `gather_output` is true and `tp_size > 1`. Row: when `reduce_results` is true
   and `tp_size > 1`.
2. On rank 0 only. The all-reduce sums the partial results, so a bias on every rank would count n times.
3. It returns the input unchanged. Otherwise it dispatches to the device communicator.
4. ExternalDP x DP x PP x PCP x TP, with TP innermost, so a TP group is a run of consecutive ranks.
   Whether consecutive ranks share a node depends on the launcher's rank-to-host mapping.
5. Not established: which device communicator runs, and the rank-to-host mapping. Anything else a
   learner claims: verify at the pinned commit.
