# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted file; the breaks are made by the learner.

## Reference run

Ledger, with the assumed `DEVICE` and `LIVE_VALUES` (contiguous layout):

| n | Block | Unfused warm (us) | Fused warm (us) | Break-even calls |
|---|---|---|---|---|
| 100 | 256 | 16.50 | 8.50 | 6249 |
| 65,536 | 256 | 19.62 | 9.81 | 5097 |
| 65,536 | 512 | 19.12 | 11.12 (1.31 spill) | 6251 |
| 65,536 | 2048 | 23.05 (3.93 spill) | 13.09 (3.28 spill) | 5018 |

NumPy on one CPU, median us:

| n | Block | Eager | Preallocated | Fused blocks |
|---|---|---|---|---|
| 1,000 | 256 | 3.6 | 3.1 | 8.9 |
| 65,536 | 256 | 87 | 81 | 522 |
| 65,536 | 8192 | 86 | 81 | 89 |
| 2,000,000 | 256 | 2731 | 2574 | 15572 |
| 2,000,000 | 8192 | 2505 | 2360 | 2564 |

**Hypothesis: the two parts disagree, and that is the lesson.** Under the assumed device,
fusion won warm in all 32 cells and lost only when cold (50 ms of compile needs about
4,400 to 6,300 calls to pay back). No adversarial warm shape was found there. The
simulated win follows from an assumed 8 us launch; it is not evidence about a GPU. In
the NumPy measurement, fused blocks were rolled back in all 8 cells against both
baselines: a "launch" is now a Python loop step with five NumPy calls, and small blocks
pay it many times. The ledger has no term for that per-block cost beyond `wave_us`.
Timings vary by machine; a learner may see a win at block 8192.

## Expected answers

- Launches 2 to 1; bytes per element 4 to 2 accesses, as in the lesson.
- Missing mask: the toy raises `OutOfBounds`. A real device may read or overwrite
  neighboring memory without an error.
- Making fusion lose warm: for example more live values in the fused kernel, or fewer
  register bytes with a large n and block. The learner must say it is an assumption.
- One block size per shape means one compile per shape.
- Shuffled pairs: machine drift no longer cancels, so the interval widens and the
  verdict tends toward "inconclusive".

The GPU extension was not executed by the author; no expected values are given.
