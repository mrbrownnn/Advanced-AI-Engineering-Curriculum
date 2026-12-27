# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Cost (reference run: one block, d 64, 4 heads, batch 2, 30 s)

| | 4x | 8x | Ratio |
|---|---|---|---|
| T | 750 | 375 | 2.00 |
| one score tensor | 18.0 MB | 4.5 MB | 4.00 |
| peak live tensor bytes in training | 59.0 MB | 17.5 MB | 3.36 |
| forward time, median of 7 (varies by machine) | 13.2 ms | 4.8 ms | about 2.7 |

The first two rows are arithmetic. The peak is below 4x because activations that are linear in T
are part of it. The time is below 4x because the first convolution runs at the full feature rate in both models.

## Feasibility (2000 synthetic utterances, 8-20 letters per second)

| Infeasible share | all | slow 8-12 | medium 12-16 | fast 16-20 |
|---|---|---|---|---|
| characters, 4x | 0.000 | 0.000 | 0.000 | 0.000 |
| characters, 8x | 0.663 | 0.049 | 0.978 | 1.000 |
| characters, 4x, 1.3x speed | 0.133 | 0.000 | 0.000 | 0.402 |
| characters, 8x, 1.3x speed | 0.892 | 0.688 | 1.000 | 1.000 |
| BPE-1024, all four conditions | 0.000 | 0.000 | 0.000 | 0.000 |

At 8x there are 12.5 frames per second, so 12.5 letters per second is the ceiling without repeats.
The largest need/T for BPE at 8x and 1.3x speed is 0.875: feasible, but with little room.

**Hypothesis, cost and feasibility part: held here.** The shares follow from the assumed speaking rates
and from how well BPE compresses these invented words. A real manifest gives other numbers.

Wrong hop (12.5 ms true, 10 ms assumed, 8x): reported minus true is 0 at the start, -2 s at 10 s,
-12 s at 60 s and -60 s at 300 s. It is proportional to time. A constant offset is the same at every
frame, so frame 0 and any late frame separate them.

## WER (reference runs, 120 test utterances, model seed 0)

| | 150 steps | 600 steps |
|---|---|---|
| characters 4x | 0.238 [0.197, 0.282] | 0.123 [0.084, 0.166] |
| characters 8x | 0.768 [0.721, 0.814] | 0.682 [0.628, 0.734] |
| BPE-64 4x | 0.587 [0.539, 0.631] | 0.084 [0.058, 0.110] |
| BPE-64 8x | 0.292 [0.242, 0.342] | 0.149 [0.114, 0.188] |
| 8x minus 4x, characters | +0.530 [+0.474, +0.586] | +0.559 [+0.493, +0.622] |
| 8x minus 4x, BPE-64 | **-0.296** [-0.347, -0.243] | **+0.065** [+0.030, +0.104] |

- **The BPE conclusion changes sign with the training budget.** At 150 steps the 4x BPE model is not
  trained yet. Both intervals exclude zero, and both are right about their own trained models. The bootstrap
  over utterances says nothing about training. Model seeds 1 and 2 at 150 steps give -0.312 and -0.160,
  so more seeds would not have shown it either. Only the larger budget does.
- Characters at 8x: 48% of the training set has a zeroed loss. More training does not repair it. On the
  infeasible part of the test set WER is 0.91 (150 steps) and 0.86 (600 steps); on the feasible part 0.61 and 0.49.
- The reported loss does not show the zeros: they lower the mean. Count T < U + r before training.
- At 1.3x speed the 64-piece BPE does have infeasible utterances at 8x (0.11), unlike BPE-1024 on the
  manifest. Fewer pieces mean more tokens per word.
