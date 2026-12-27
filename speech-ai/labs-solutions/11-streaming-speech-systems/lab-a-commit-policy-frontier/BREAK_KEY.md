# LAB A — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; labs B and C do.
All numbers come from the reference run: 4 synthetic recordings of 120 s per cell, simulated
recogniser and compute time. They say nothing about a real model.

## Hypothesis: direction held, size did not

| C = 1.0 s | Mean latency | Saved vs LocalAgreement-2 | Hypothesis C - 0.02 x threshold |
|---|---|---|---|
| LocalAgreement-2 | 1.91 s | | |
| AlignAtt, 10 frames | 0.81 s | 1.10 s | 0.80 s |
| AlignAtt, 25 frames | 1.07 s | 0.84 s | 0.50 s |
| AlignAtt, 50 frames | 1.57 s | 0.34 s | 0.00 s |

At 10 frames and above, AlignAtt saves 0.27 to 0.39 s more than predicted at every chunk size. Mean compute plus transport
is about 0.23 s, so the formulas give 1.73 s and 1.23 s at 25 frames. The gap has two parts:

- **LocalAgreement-2 is 0.18 s later than its formula.** The formula assumes that a word is right
  the first time it is complete. A word that still changes needs a third update, and it holds
  back every word behind it.
- **AlignAtt is 0.16 s sooner than its formula.** The threshold is applied to the attention peak,
  which the toy puts at 60% of the word, not at the word end. That is 0.4 of a mean word of
  0.39 s. With the peak at 30%, 60% and 100% of the word the saving is 0.95, 0.84 and 0.69 s.
  The last value still exceeds 0.50 s because the LocalAgreement part remains.

The formula measures latency from the word end, and the threshold does not. A learner who says
this has the main point of the lab.

## Stability and errors

- LocalAgreement-2 shows 0.97, 0.52 and 0.29 revisions per committed word at C = 0.5, 1 and 2 s.
- AlignAtt has 0 revisions by construction. Its cost is WER: 0.159, 0.121, 0.033 and 0.015 at
  0, 10, 25 and 50 frames (C = 1, truncation handling on).
- Truncation handling matters only at small thresholds. At 0 frames it changes the share of
  committed cut words from 0.307 to 0 and WER from 0.459 to 0.159. At 10 frames the change is 0.010
  to 0. At 25 frames nothing changes: a word would have to be longer than 0.5 / 0.6 = 0.83 s, and
  the longest is 0.60 s.
- Much of the remaining WER at 50 frames is the seam guard. It removes words that were truly said
  twice. Without repeated words, WER falls from 0.022 to 0.000 (LocalAgreement-2) and from 0.015 to
  0.004 (AlignAtt 50). The fixed-delay policy has no such guard and pays less here, because the toy's
  time noise is small.

## Breaks

- **Cut at chunk ends (C = 1):** AlignAtt at 0 frames without handling commits 0.403 cut words
  instead of 0.307. With 25 frames or more, and for LocalAgreement-2, nothing important changes.
- **No trimming, 20 minutes, one stream:** mean compute per update is 1.02, 3.16, 5.25 and 7.33 s in
  the four 5-minute parts, against 0.18 s with trimming. Updates per part fall from 300 to 239, 95,
  57 and 41. The loop takes all waiting audio when it is late, so the effective chunk grows with
  the compute time. The toy has no 30 s window limit, so this is the unlimited case.
- **VAD control:** finalising after 0.5 s of silence takes LocalAgreement-2 from 1.91 to 1.85 s and
  leaves AlignAtt unchanged. It helps only words just before a pause.

## Censoring

Latency covers correctly recognised words only. AlignAtt at 0 frames without handling looks
fastest (0.66 s), but 46% of its words are wrong and are not in that mean.
