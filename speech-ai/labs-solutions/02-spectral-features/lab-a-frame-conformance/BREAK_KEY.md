# LAB A — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.

## Reference results (measured with `torch.stft`, float64)

28 clips: 7 lengths times 4 kinds. Every frame count was as predicted. The changed frames
were exactly the predicted edge frames, and the interior difference was 0 in every clip.
The numpy reference matches `torch.stft` to a relative error of about 5e-16.

| Samples | Centered | Snip | Edge frames |
|---|---|---|---|
| 300 / 399 / 400 | 2 / 3 / 3 | 0 / 0 / 1 | all of them |
| 4,800 (0.3 s) | 31 | 28 | 0, 1, 29, 30 |
| 16,000 | 101 | 98 | 0, 1, 99, 100 |
| 16,050 | 101 | 98 | 0, 1, 100 |
| 116,800 (7.3 s) | 731 | 728 | 0, 1, 729, 730 |

**Hypothesis: held for "no interior frame changes" and for the counts and the grid. It did
not hold as a general statement for "2 at each end".** There are always 2 at the start
(for clips of at least 160 samples). At the end the number depends on r = L mod 160. The last frame always reads
padding. The one before it does so only when r < 40. So a random length has two end edge
frames in 1 case of 4 and one in 3 cases of 4. The worked examples (16,000 and 116,800)
both have r = 0. A learner who reports this has understood the lesson.

Grid: snip frame 0 is centred at sample 200 = 12.5 ms = 1.25 centered frames. The closest
two centres ever get is 40 samples, so no frame lines up.

## BREAK answers

1. The 0.3 s clip has 31 centered frames, of which 4 are edges: 13%, against 0.5% at 7.3 s.
   A clip shorter than 400 samples has no snip frames. A service must handle an empty matrix.
2. It depends on the statistic. As a share of peak power the loud onset leads (0.71, against
   0.54-0.56 for noise, 0.27-0.38 for the tone and at most 0.45 for the words, in clips of 0.3 s and longer). In maximum dB
   the noise clip leads (84 dB, against 34-37 dB for the onset): one nearly empty bin in one of the two matrices
   is enough. Maximum log difference finds *where* two frontends differ; it does not
   rank how much they differ.
3. Symmetric against periodic Hann changes every frame, not only the edges. On one
   utterance the interior maximum was 24 dB in the log domain, but only 0.5% of peak power.
   A difference everywhere points upstream; a difference in edge frames points to padding.

Section 7: the shift is 12.5 ms. For 7.3 s, snip centres run from sample 200 to 116,520, so
centered frames 0, 1 (before) and 729, 730 (after) have no label within the snip range.

## Mutations the tests catch

`>=` in the end-edge rule, reflect that repeats the end sample, a symmetric window called
periodic, a negative count for very short clips, magnitude instead of power.
