# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's is in LAB C.
All scores come from a synthetic mixture with an exact velocity field. They are not results of
Matcha-TTS, F5-TTS, or any other model.

## Reference run (30 sentences x 12 tokens x 2 seeds; real tokens: error 0.001, similarity 0.848, off-mode 0.98)

| Steps, guidance, schedule | Predictions | Content error | Similarity | Off-mode |
|---|---|---|---|---|
| 1, 0, uniform | 1 | 0.000 | 1.000 | 1.67 |
| 2, 0, uniform | 2 | 0.000 | 0.962 | 0.84 |
| 4, 0, uniform | 4 | 0.000 | 0.904 | 0.49 |
| 32, 0, uniform | 32 | 0.007 | 0.869 | 0.89 |
| 1, 2, uniform | 2 | 0.067 | 1.000 | 9.26 |
| 2, 2, uniform | 4 | 0.114 | 0.903 | 2.14 |
| 2, 2, uniform, first step unguided | 3 | 0.100 | 0.927 | 5.58 |
| 3, 2, uniform | 6 | 0.019 | 0.921 | 0.74 |
| 3, 2, uniform, first step unguided | 5 | 0.043 | 0.898 | 0.98 |
| 4, 2, uniform | 8 | 0.001 | 0.929 | 0.63 |
| 4, 2, sway -1 | 8 | 0.025 | 0.909 | 0.83 |
| 7, 2, table | 14 | 0.000 | 0.929 | 0.61 |
| 7, 2, table + sway -1 | 14 | 0.025 | 0.909 | 0.82 |
| 32, 2, uniform | 64 | 0.000 | 0.915 | 1.00 |

**Hypothesis: did not hold in this toy. Report it that way.**

- *Order of degradation.* Without guidance, neither content error nor similarity gets worse with fewer
  steps. Similarity goes *up*, to 1.000 at one step, because the average of the two modes sits exactly
  on the target voice. That is the averaging of Lesson 8.6, and a score against one reference vector
  rewards it. With guidance, content error breaks first (0.114 at two steps) while similarity moves by
  about 0.01.
- *First-step guidance.* Skipping it changes similarity by +0.024 at two steps and -0.023 at three, and
  makes no visible difference from four steps on. It does not explain a similarity loss here, because
  there is hardly any loss.
- What this shows: a similarity above that of real tokens is a warning, not a win. The third score is
  needed. Off-mode is far above 1 for one step (wrong place) and below 1 for 3-7 steps (too little
  variation, which would sound flat).
- What it does not show: the paper result in Lesson 8.7 concerns trained models. Here the field is exact
  and the speaker part is given perfectly. A trained network can lose the speaker in ways that this toy
  cannot. The finding to carry over is the experiment design, not the ranking.

## BREAK answers

1. Content error, then off-mode. Guidance multiplies the first large step by 3 * cond - 2 * uncond and
   throws the token past its target; only one more step is left to repair it.
2. It falls back to a uniform grid without a message. 8 steps with and without the table are the same run.
   Log the grid, not only the step count.
3. The table grid starts 0, 0.0625. With sway it starts 0, 0.0048, and four of the seven steps lie below
   0.08, so the last three do most of the work. The scores match those of 4 swayed steps (error 0.025) at
   almost twice the cost. Table and sway solve the same problem; use one.
4. See above: not consistently, in this toy. It does save one prediction per utterance.

Budget of 16 predictions: 7 steps with guidance 2 and the table (14), or 7 uniform steps (14, error 0.000,
off-mode 0.76). The two cannot be separated on content error here. Off-mode is closer to that of real
tokens with the uniform grid.
