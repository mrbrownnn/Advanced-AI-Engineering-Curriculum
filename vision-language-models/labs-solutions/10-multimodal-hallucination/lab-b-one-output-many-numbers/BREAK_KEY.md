# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug (that one is in LAB D).
All numbers: toy model `base`, 500 synthetic scenes, 3000 questions per split, greedy decoding.

## Reference run, adversarial split

| Scorer, no suffix | Acc | P | R | F1 | Y | unread |
|---|---|---|---|---|---|---|
| official POPE | 0.621 | 0.573 | 0.956 | 0.716 | 0.835 | 0 |
| VCD | 0.638 | 0.744 | 0.420 | 0.537 | 0.282 | 0 |
| RePOPE (drops 754) | 0.852 | 0.817 | 0.766 | 0.791 | 0.343 | 754 |
| lmms-eval, before #1592 | 0.394 | 0.817 | 0.895 | 0.854 | 0.500 | 1604 |
| lmms-eval `f95f681` | 0.394 | 0.817 | 0.895 | 0.854 | 0.257 | 1604 |
| lmms-eval `b328f2b` | 0.394 | 0.817 | 0.420 | 0.555 | 0.257 | 1604 |

With the one-word suffix, every scorer gives Acc 0.836, P 0.804, R 0.889, F1 0.844, Y 0.552,
except that the pre-#1592 rule reports Y 0.500.

| Spread over the six scorers | recall | F1 | Y | SE of accuracy, simple / clustered |
|---|---|---|---|---|
| random, no suffix | 0.527 | 0.342 | 0.570 | 0.0086 / 0.0065 |
| popular, no suffix | 0.536 | 0.329 | 0.433 | 0.0074 / 0.0042 |
| adversarial, no suffix | 0.536 | 0.317 | 0.578 | 0.0089 / 0.0057 |
| each split, one-word suffix | 0 | 0 | 0.023 to 0.052 | 0.005 to 0.007 |

## Did the hypothesis hold?

1. **Spread above the standard error: only without the suffix.** With one-word answers the spread in recall
   and F1 is exactly 0. The toy never leaves the format; a real model sometimes does, so expect a small
   number there and measure it. Without the suffix the spread is more than 30 times the standard error.
2. **Old recall highest where the parse rate is lowest: held in order, weakly in size.** Parse rate 0.427 gives the
   highest `f95f681` recall (0.897); parse rate 1.0 gives 0.889 to 0.891. That difference is noise-sized. The large effect is
   old against new recall on the same outputs: 0.895 against 0.420. The old rule hides 55% of the positives; it
   does not have to push recall up, because the answers it can read may be no better than the rest.
3. **Yes-ratio before #1592 is 0.5 on every split: held, by arithmetic.** It is computed from balanced labels.

The size of the spread follows from the five answer styles in the toy's training text. Do not quote it.

## Expected answers

- "There is a X in the image." and "I can see a X.": official yes (right by accident), VCD a miss, lmms-eval and RePOPE unread.
- "I cannot see a X.", "Not visible.", "NO": official says yes, so false positives and Y 0.835. VCD and RePOPE find "no" in "cannot" and "not".
- RePOPE has the best-looking accuracy because it scores the 2246 answers that it can read.
- The clustered standard error can be smaller than the simple one. Every image has three yes and three no questions.
  When the parser errs on one side of the labels, each image has nearly the same number of errors, so image totals vary less than independent
  trials would. Correlation inside an image is not always positive.
- The monitor test: feed predictions that are all "yes". A yes-ratio that stays at 0.5 cannot fire.

## Mutations tried

Whole-text instead of first-sentence test, case-insensitive official test, commas kept, whole-word VCD test, an extractor
that reads any opening yes/no, declarations without a word border, RePOPE order swapped, unread positives in or out of recall
under the wrong harness, unread negatives as false positives, unread hidden in fn/fp, design effect with k instead of k - 1,
question count instead of image count in the clustered formula, label yes-ratio without unread: each fails a test.
