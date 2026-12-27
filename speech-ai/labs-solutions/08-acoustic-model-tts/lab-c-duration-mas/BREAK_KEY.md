# LAB C — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_aligner.py` pads the batch with zeros and then walks back from the last *padded* frame
instead of the last frame of each utterance. Frames that do not exist are handed to symbols. Because
the padded scores are all zero, the search may also place late symbols entirely inside the padding, so
the earlier durations are wrong too, not only the last one.

| Batched aligner, 32 utterances | Batch 1 | Batch 4 | Batch 16 |
|---|---|---|---|
| bugged: mean frames per symbol | 6.88 | 9.45 | 9.87 |
| bugged: mean absolute error | 0.01 | 4.30 | 4.72 |
| fixed: mean absolute error | 0.01 | 0.01 | 0.01 |

The log line looks plausible: 9.45 frames per symbol is not absurd, the minimum is at least 1, and
nothing crashes. Shortest route: the durations of an utterance must sum to its own T. They sum to the
batch maximum. Second route: align one utterance alone and inside a batch. The result must not change.
Example from the tests, shape (3, 9) in a batch padded to 20: got [8, 11, 1], correct [2, 1, 6].

Fix: count and move only while j is below the utterance's own frame count (the reference), or start
each walk at its own last frame. The forward table needs no change, because later columns do not feed
back into earlier ones. Short utterances in mixed batches are hurt most. Sorting by length hides the
bug and does not remove it.

## Length control (100 synthetic sentences, 10% short symbols)

Achieved ratio, with the share of symbols that get zero frames:

| Requested | FastSpeech 2 | VITS | Matcha |
|---|---|---|---|
| 0.5 | 0.460 (0.091) | 0.536 (0) | 0.499 (0.029) |
| 0.8 | 0.737 (0.091) | 0.813 (0) | 0.799 (0.014) |
| 1.2 | 1.143 (0.009) | 1.185 (0) | 1.199 (0) |
| 1.5 | 1.460 (0.009) | 1.465 (0) | 1.499 (0) |
| 2.0 | 2.000 (0.009) | 1.931 (0) | 2.000 (0) |

**Hypothesis: held.** Above 1, FastSpeech 2 delivers less change than requested (14.3% instead of
20%). Below 1 it delivers *more* change than requested (26.3% shorter instead of 20%). The
invariant is "never more frames than requested"; a learner who writes "always a smaller change" is wrong
below 1. The lesson's own example shows it: 23/30 = 0.767 at 0.8. The VITS part also held: ceil never gives zero frames.

- VITS misses in the other direction below 1 and also falls short above 1, because its base length is
  already rounded up. At 2.0 it is the least accurate of the three.
- Matcha is close to proportional in total, since its rounding acts on cumulative ends. It can still drop
  symbols below 1: six symbols of one frame at 0.5 give [1, 0, 1, 0, 1, 0]. That no
  symbol drops to zero is true for the example in Lesson 8.5 and for a scale of at least 1 up to the cut of the final frame.
  It is not a guarantee.
- FastSpeech 2 loses 9.1% of symbols at 0.8 because one-frame symbols become int(0.8) = 0. With no short
  symbols the share is about 0.001. The 9.1% follows from the assumed 10%.
- Hand answer at 0.5: FastSpeech 2 [4, 1, 0, 9], VITS [5, 2, 1, 11], Matcha [5, 2, 1, 10].
- One-symbol word of 0.45 frames: FastSpeech 2 emits nothing, the others emit one frame.

## MAS (40 synthetic utterances, 24 symbols)

| Condition | Mean absolute error | Exact share | Extra frames on the two neighbours |
|---|---|---|---|
| clean | 0.00 | 1.00 | 0.0 |
| weak prior | 2.04 | 0.62 | -0.6 |
| laughter, 40 frames | 2.20 | 0.89 | 15.5 |
| laughter with wide filler symbols | 0.18 | 0.83 | 0.0 |
| four symbols missing from the text | 1.65 | 0.91 | 19.7 |

Only 15.5 of the 40 laughter frames landed on the direct neighbours. The search is global: it moves the
boundaries of symbols further away when their Gaussians fit the noise better. The filler absorbs the
noise, but each filler must take at least one frame, so exact matches fall from 0.89 to 0.83.
