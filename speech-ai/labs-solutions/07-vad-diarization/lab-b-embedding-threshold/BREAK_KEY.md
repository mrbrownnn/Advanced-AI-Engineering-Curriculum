# LAB B — Instructor Key

Open only after submitting the lab report. No planted bug in this lab.

All numbers come from simulated speakers and a tiny encoder. They are not results for ECAPA,
VBx, or pyannote.

## EER and cosine against duration (60 unseen speakers, 4 segments each)

| Seconds | EER | Same speaker, mean (sd) | Different, mean (sd) |
|---|---|---|---|
| 0.5 | 0.075 | 0.81 (0.10) | 0.33 (0.23) |
| 1.0 | 0.025 | 0.89 (0.06) | 0.41 (0.21) |
| 2.0 | 0.008 | 0.94 (0.03) | 0.40 (0.20) |
| 4.0 | 0.000 | 0.97 (0.02) | 0.42 (0.22) |

Short turns spread the same-speaker cosines downwards. A threshold fitted on 4 s turns cuts them off.

## Threshold sweep (8 sessions per cell, overlap kept)

| Speakers | Best AHC: distance, count, confusion | Best VBx: distance, count, confusion | Oracle count | Oracle, two pass |
|---|---|---|---|---|
| 2 | 0.4, 11.1, 0.074 | 0.6, 3.1, 0.023 | 0.130 | 0.013 |
| 4 | 0.6, 6.4, 0.048 | 0.6, 6.2, 0.046 | 0.061 | 0.032 |
| 8 | 0.5, 13.1, 0.062 | 0.5, 12.8, 0.059 | 0.156 | 0.028 |

Confusion for four speakers, AHC, distance 0.3 to 0.9: 0.220, 0.092, 0.070, 0.048, 0.080,
0.214, 0.445. The curve is U-shaped, and it is much steeper on the merging side.

**First part of the hypothesis: did not hold.** Confusion is lowest *above* the true count, and
the oracle-count run is worse than the best threshold. Mechanism: a few short or overlapped
turns sit far from everything and form clusters of one. With a fixed budget of K clusters each of
them takes a place, so two real speakers are merged. That costs minutes to save a second.

**Second part: held only in the causal sense.** Under the oracle count, short or overlapped turns hold
0.31 of the wrong time against 0.22 of all time. The other 0.69 sits in long clean turns, the
victims of the merge. Read as "where is the error", the hypothesis fails. The two-pass arm
answers "what caused it": when those turns do not take part in building the clusters, confusion
falls to 0.013-0.032. A report that stops at the table draws the wrong conclusion.

Consequence for the Lesson 7.4 hint ("if confusion stays high with the oracle count, the
embeddings are the bottleneck"): it needs one more check. High confusion can also come from outliers
that use up the count. Compare with an oracle run on reliable turns only. A minimum cluster
size serves the same purpose in production pipelines.

Excluding overlap from the embedding did not help here in general (oracle count: 0.184, 0.086, and 0.160 against
0.130, 0.061, and 0.156). It removes contamination but shortens the segment.

## Breaks (four speakers, 8 sessions; confusion, with the count in brackets)

| Condition | Threshold 0.6 | Oracle count | Forced 2 | Forced 8 |
|---|---|---|---|---|
| baseline | 0.108 (6.5) | 0.145 | 0.472 | 0.055 |
| similar voices | 0.554 (4.2) | 0.548 | 0.643 | 0.249 |
| channel change | 0.310 (6.5) | 0.302 | 0.508 | 0.279 |

- Similar voices: the estimated count looks right (4.2) while more than half of the time is wrong.
  The count is not a quality measure.
- Channel change: a speaker is far from their own earlier turns. More clusters do not repair it,
  because one speaker then holds two names.
- A count forced too low is far worse than one forced too high.

These means have no interval and only 8 sessions each. Small gaps, such as AHC against VBx at
four speakers, are not evidence.
