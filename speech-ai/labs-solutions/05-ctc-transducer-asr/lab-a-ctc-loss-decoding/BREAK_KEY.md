# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

In `starter/bugged_beam.py`, when a prefix is extended with a label equal to its last label,
the new prefix receives the *total* mass (`total + lp`). Only the mass that ends in blank may
do that (`ends_blank + lp`). Without a blank in between, the repeat merges into the same
prefix, and that mass was already counted there. So paths like `aa` are counted for "a" and
for "aa".

Shortest route: open the beam (`beam=10_000`) on a 5-frame, 3-symbol input and compare each
mass with `log_likelihood`. The lengths that disagree all contain a doubled label, or extend
one: 14 of 25 labellings in the test. The masses also sum to more than 1.

Symptom in the grid: the beam search without LM is *worse* than greedy, because it doubles letters.

| Synthetic test set, 80 utterances | Bugged | Fixed |
|---|---|---|
| greedy | 0.495 | 0.495 |
| beam 8, no LM | 0.667 | 0.443 |
| beam 8 + LM, dev weights (0.3, 1.0) | 0.333 | 0.126 |

The LM still helps a lot with the bug present, so "fusion lowered WER" does not show that the search is right.

## Loss check (reference run)

- 400 cases, 46 infeasible. The three sets agree: T < U + r, infinite library loss, infinite hand loss.
- All 46 have T >= U, by construction of the generator. A check for T >= U alone finds none.
- Largest relative gap for finite losses: 3e-16.
- `zero_infinity` reports 46 losses as exactly 0. They look like perfect utterances and pull the mean loss down.
- Blank inside the target: the library returns a finite loss (17.5) and no error. The reference raises `ValueError`.

## Decoder grid (reference run, beam 8)

| Dev, alpha 0.3 | beta 0 | 0.5 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| WER | 0.142 | 0.089 | **0.079** | 0.100 | 0.337 |
| insertions | 0.000 | 0.005 | 0.005 | 0.026 | 0.163 |
| deletions | 0.053 | 0.021 | 0.016 | 0.000 | 0.005 |

| Test | WER, 95% interval | S / I / D |
|---|---|---|
| greedy | 0.495 [0.441, 0.556] | 0.399 / 0.063 / 0.033 |
| LM, dev weights | 0.126 [0.081, 0.170] | 0.090 / 0.014 / 0.022 |
| LM, beta 3 | 0.429 [0.342, 0.517] | 0.210 / 0.213 / 0.005 |
| capitalized LM, dev weights | 0.571 [0.515, 0.623] | 0.344 / 0.003 / 0.224 |
| blank read as last class | 1.027 [0.997, 1.060] | 0.929 / 0.066 / 0.033 |

**Hypothesis: held here.** That the LM helps follows partly from the setup: the text comes from a
bigram chain and the LM is a bigram estimated from the same chain. The size of the gain does not transfer.

- alpha and beta trade off along a diagonal. At alpha 1.0 the bonus 3.0 gives WER 0.084, close to the
  best point, while at alpha 0.3 the same bonus gives 0.337. "Beta 3 is too large" is only true for a given alpha.
- The dev differences between (0.3, 1.0), (1.0, 3.0) and (0.3, 0.5) are far inside the intervals. The chosen point is one of several.
- Lesson 5.2 warns that a bonus tuned on short utterances raises insertions on long ones. That did **not**
  show here: 0.008 insertions on long utterances against 0.014 on short ones. The generator has the same
  noise and word statistics at every length, so there is nothing for the bonus to mismatch.
- The capitalized LM treats every word as unknown. Each word then costs the same large penalty, so the
  decoder removes words: deletions rise from 0.022 to 0.224. A wrong blank index gives substitutions almost everywhere.
- Beam width 1 / 2 / 4 / 8 / 16: WER 0.454 / 0.352 / 0.202 / 0.126 / 0.120, at about 0.4 / 0.8 / 1.5 / 3.3 / 6.2 ms per utterance in pure Python.
