# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's is in LAB C.
All numbers describe the hand-set toy, not a Tacotron 2 checkpoint.

## Reference run (20 sentences per cell, cap 1000, threshold 0.5)

| Input | ok | repeat | truncated | Diagonality | Symbol error rate |
|---|---|---|---|---|---|
| plain, 2 / 5 / 8 s | 1.00 | 0.00 | 0.00 | 1.00 / 1.00 / 0.99 | 0.00 |
| plain, 11 s | 0.75 | 0.25 | 0.00 | 0.98 | 0.00 |
| plain, 14 s | 0.00 | 0.00 | 1.00 | 0.83 | 0.18 |
| plain, 20 s | 0.00 | 0.00 | 1.00 | 0.39 | 0.50 |
| repetitive, 2 / 5 s | 1.00 / 0.95 | 0.00 / 0.05 | 0.00 | 1.00 / 0.99 | 0.00 |
| repetitive, 8 s | 0.30 | 0.70 | 0.00 | 0.98 | 0.02 |
| repetitive, 11 s | 0.05 | 0.75 | 0.20 | 0.96 | 0.04 |
| repetitive, 14 / 20 s | 0.00 | 0.00 | 1.00 | 0.70 / 0.39 | 0.27 / 0.49 |

**Hypothesis: held in this toy, for two different reasons.**

- Cap hits on 14 s and 20 s inputs are arithmetic (more than 1000 frames are needed). They say
  nothing about attention. With a cap of 2000, plain 14 s sentences go from 0.18 to 0.01 symbol error.
- Repetition causes backward moves from 8 s on. At 11 s it also pushes 20% of the sentences over the
  cap, while plain text of the same length has none.
- Low diagonality at 14 s and 20 s is mostly a side effect of the cut: the measure divides by the
  frames that were produced, so a truncated run looks off-diagonal even when attention moved in order.

## BREAK answers

1. Cap 2000 repairs the truncated plain sentences (0.70 ok, 0.30 repeat). It makes a gate that never
   fires twice as expensive: threshold 0.99 gives 2000 frames for every sentence, 4.6 times the natural
   length at 5 s.
2. Repeats barely change the length: at 8 s the length ratio is 1.00 against 0.98 for plain text. The
   length alarm has precision 0.98 and recall 0.95 over all runs, and 0.00 and 0.00 over uncapped runs.
   Only 4 uncapped runs have more than 5% errors, so the second pair is weak evidence, but the
   mechanism is clear: a small repeat is well inside the band of 6.13-7.91 frames per symbol.
   The alignment label finds all of them, with many false alarms (precision 0.11).
3. At 5 s: threshold 0.9 gives 0.30 repeat, 0.95 gives 0.90 repeat (extra wandering after the last
   symbol), 0.99 gives babble in every run. The toy gate saturates near logit 2 plus noise, and 0.99
   needs 4.6. That a threshold can be unreachable is built in; where it starts to hurt is measured.
4. `content_weight=2`: 0.90 ok at 5 s, but every 14 s sentence skips (symbol error 0.50) with a length
   ratio of 1.01. A short-sentence test set would pass this decoder, and so would a length check.

Report section 8: the gate may fire on the last allowed frame. Then frames equals the cap and the run
is complete. Log the exit reason, not only the count.
