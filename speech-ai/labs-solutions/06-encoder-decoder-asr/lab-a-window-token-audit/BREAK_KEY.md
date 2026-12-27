# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the learner breaks
the inputs. The recognizer is a toy, so its error rates say nothing about Whisper.

## Geometry (exact)

| Clip | Windows | Real positions | Padding |
|---|---|---|---|
| 2 s | 1 | 100 | 0.9333 |
| 5 s | 1 | 250 | 0.8333 |
| 12.6 s | 1 | 630 | 0.58 |
| 30.01 s | 2 | 1500, then 1 | 0, then 0.9997 |

Mel shape is (80, 3000) or (128, 3000) for every window. The last 10 ms of the 30.01 s clip
cost a full encoder pass.

## Ids (exact)

**First half of the hypothesis: holds.** `translate` through `timestamp_begin`, and the
vocabulary size, move by exactly 1. `eot`, `sot` and the 99 shared languages do not move. The
old id of `<|translate|>`, 50,358, becomes a language token, so an old hard-coded translate
prefix now asks for a language in the task position.

This follows from the token order alone, so the experiment could only fail if the order in
Lesson 6.2 were wrong. The real test is the comparison with a loaded tokenizer.

## Language policy (toy recognizer, both checkpoints agree)

**Second half: holds.** WER over the whole file:

| File | Once | Per window | Forced to the longer language |
|---|---|---|---|
| en 35 s, x01 145 s | 0.806 | 0.028 | 0.194 |
| x01 35 s, en 145 s | 0.806 | 0.028 | 0.194 |
| x01 35 s, x02 145 s | 0.806 | 0.028 | 0.194 |
| silence 30 s, x02 60 s | 1.000 | 0.000 | 0.000 |

- 0.806 = 290 of 360 words: every word of the second language. The lexicons are disjoint,
  so "wrong language means wrong word" is an assumption. The number of affected windows is
  the finding, not the size of the WER.
- Per-window detection still loses window 2: 10 of its 60 words are in language 1 (WER 0.17).
  One language per window cannot represent a switch inside a window.
- Forcing the main language is worse than detection here (0.194) because the file really
  has two languages.

Silent first window: `en` with probability 0.548 after the mask, but a language mass of only
0.0002 before it. The toy's prior is assumed (en gets +1). The mechanism is general: after
the mask something always wins. Log the mass, or the no-speech probability, next to it.

## Feature mismatch (toy)

| Input to the 128-bin model | Result |
|---|---|
| 80 bins as they are | ValueError with both sizes |
| zero-padded to 128 | WER 0.92, detected `en` with p = 0.993 |
| rows stretched to 128 | WER 0.52, detected `en` with p = 0.99995 |
| correct features | WER 0.00 |

The crash is the better failure. After a "repair" the language probability still looks
healthy, so it does not work as an input check. Check the shape and the feature settings.

## Hard-coded 50,364 on the 100-language checkpoint

Every time is 0.02 s late, and `<|30.00|>` parses as 30.02 s, which no window can contain.
Nobody hears 20 ms. The error matters because the code then trusts other wrong ids too.
Load-time check: `timestamp_begin - sot == 1 + L + 6`.
