# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. All times are simulated. This lab has no planted
code bug. The breaks are the equal-length, slow-link, and bottleneck runs.

## Reference results (45 updates, first 5 dropped, 5 seeds, 8 of 16 GPUs roll out)

| Tail | System | s/update | Trainer busy | Rollout busy | Mean lag | Largest lag (mean over seeds) | Above eta |
|---|---|---|---|---|---|---|---|
| equal | sync shared (colocated) | 160 | 0.37 | 0.62 | 0 | 0 | |
| equal | sync split (disaggregated), eta 0 | 325 | 0.37 | 0.62 | 0 | 0 | 0 |
| equal | eta 1 to 8 | 200 | 0.60 | 1.00 | 1.00 | 1 | 0 |
| heavy | sync shared | 978 | 0.06 | 0.10 | 0 | 0 | |
| heavy | sync split, eta 0 | 1064 | 0.11 | 0.18 | 0 | 0 | 0 |
| heavy | eta 1 | 197 | 0.61 | 0.95 | 1.00 | 7 | 0.137 |
| heavy | eta 2 | 192 | 0.62 | 0.98 | 1.16 | 7 | 0.052 |
| heavy | eta 4 | 192 | 0.62 | 0.98 | 1.16 | 7 | 0.011 |
| heavy | eta 8 | 192 | 0.62 | 0.98 | 1.16 | 7 | 0 |

With 12 of 16 GPUs in the rollout pool the trainer becomes the bottleneck:

| eta | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Trainer busy | 0.21 | 0.92 | 0.98 | 0.98 | 0.98 |
| Mean lag | 0 | 1.00 | 2.00 | 3.99 | 7.46 |

## Hypotheses

- **CLM-041, utilization: held.** It jumps from eta 0 to 1 and is flat after eta 2. Part of
  this follows from the design: at eta 0 the two pools take turns.
- **CLM-041, lag rises with eta: held only when the trainer is the bottleneck.** With 8
  rollout GPUs, generation is the bottleneck, the pool stays short, and lag stops at 1.16
  from eta 2 on. With 12 rollout GPUs, lag rises almost one for one with eta, and past eta 2 it buys
  nothing. A larger eta is then pure cost.
- **CLM-026 accounting within 0.05: held in 5 of 6 synchronous runs.** It is exact for the
  shared layout, which has 128 slots for 128 responses. It fails for equal lengths on the
  split layout (0.445 against 0.616): 64 slots need two waves, and the closed form assumes a
  slot per response. With a heavy tail the same error is hidden, because the longest
  response dominates anyway (0.881 against 0.883).

## Points to look for

- **Lag can exceed eta.** The rule bounds the *start* of a trajectory by its index. A long
  one can be overtaken by later ones and is then consumed late: 14% of samples at eta 1 with
  a heavy tail. With equal lengths nothing overtakes, and the bound holds. This depends on
  the consumption order that the lab assumes. A real trainer may drop or reorder samples.
- **Equal lengths.** The gain against the shared layout is gone (200 s against 160 s). Against
  the split layout it is still 1.6x. That part is not about long tails or the push (4.5 s):
  it comes from overlapping two stages that otherwise wait for each other. The spec says
  that gains "collapse to sync-overhead hiding". This is true here only if waiting between
  stages counts as sync overhead.
- **Slow link.** The synchronous split layout never beats the shared one here, even at
  400 Gb/s (1060 s against 978 s), because each stage has fewer GPUs. At 1 Gb/s it takes
  1172 s and at 0.25 Gb/s 1508 s. The asynchronous run still wins at 0.25 Gb/s (568 s)
  with a heavy tail.
- **Length cap.** At 4,096 tokens the shared layout goes from 978 to 197 s per update. It
  also trains with 19% of the batch masked, and the mean length of the samples that count falls from
  2,886 to 1,358. This changes the estimator, not only the system. The asynchronous gain
  shrinks from 5.1x to 1.6x, since the cap and asynchrony attack the same waiting.
- **Short samples first.** The first asynchronous batch holds the first 128 finishers. Their
  mean length is 1,167, against 2,781 in the synchronous first batch. The bias fades later
  (2,884 against 2,886), because long responses arrive eventually.
- **Rare pushes** at 1 Gb/s: pushing every 4th update recovers the time (232 to 193 s) and
  raises mean lag from 2.0 to 3.2. In the synchronous layout, lag becomes 1.5 although eta
  plays no part. eta alone does not describe staleness.
- **Not supported:** any claim about reward, accuracy, or stability.
