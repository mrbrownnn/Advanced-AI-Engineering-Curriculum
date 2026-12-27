# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's is in LAB C.

## Reference run (200 synthetic sentences, simulated listener)

First fault, share of sentences at 2% acoustic word error:

| Setting | normalization | g2p | acoustic | Unknown symbols | Vanished | Drifted words |
|---|---|---|---|---|---|---|
| baseline (rules, 1.0) | 0.600 | 0.085 | 0.055 | none | none | 0/83 |
| assisted | 0.060 | 0.075 | 0.115 | none | none | 0/83 |
| release 1.1 | 0.600 | 0.300 | 0.015 | ɾ ×20 | ɚ | 10/83 |
| no ASCII step | 0.600 | 0.035 | 0.060 | 李 ×7 | none | 0/83 |
| punctuation stripped | 0.600 | 0.085 | 0.055 | none | "," and "." | 0/83 |
| assisted + 1.1 | 0.060 | 0.600 | 0.045 | ɾ ×20 | ɚ | 10/83 |

Front-end share of heard-wrong sentences by assumed acoustic word error rate:

| Setting | 0.1% | 0.5% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| baseline | 1.00 | 1.00 | 0.92 | 0.85 | 0.76 |
| assisted | 1.00 | 0.92 | 0.52 | 0.30 | 0.21 |
| release 1.1 | 1.00 | 1.00 | 0.98 | 0.96 | 0.93 |

**Hypothesis: conditional.** It held for the rules normalizer at every rate tried. With the assisted
normalizer it held only up to about 2% acoustic word error and failed at 5% and 10%. The 0.600 is
by construction: six of ten categories are forms these rules cannot read. So the result is a
statement about the mix and the two error rates. A report that says "the front-end causes 92% of
errors" without them is wrong.

The contract column is always zero here and is left out. Every unknown symbol in this run also
differs from the intended symbol, so the earliest-stage rule calls it g2p. A pure contract fault
needs a correct symbol that the training filelist lacks. The unit tests cover that case.

## BREAK answers

1. The inventory check flags ɾ (in "better") and the vanished ɚ. It cannot name the words
   that now use ə ɹ, because both symbols are known. The drift check lists all 10 changed words.
2. ASCII step on: José becomes "jose" and Zoë "zoe", with known symbols and wrong vowels (g2p). 李
   disappears, so the word is missing and the symbol count is short. ASCII step off: José and Zoë are
   right, and 李 passes through as an unknown symbol. An encoder that drops unknown symbols silently
   would make the two 李 failures look the same.
3. Only the "vanished" side of the inventory check notices. Fault rates and word errors are identical
   to the baseline, because the simulated listener ignores pauses. In a real model the pauses would
   change; word error rate is still the wrong metric for them.
