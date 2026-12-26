# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted code bug (Lab D has
it). Its BREAK is about cases where the hypothesis fails.

## Reference run (synthetic corpus, seeds 71 and 72)

Hand-written corpus, 13 outputs, 19 claims, adjudicated labels:

| metric | value |
|---|---|
| failing responses | 9 of 13 (0.692) |
| mean claim precision / required recall | 0.567 / 0.485 |
| failing responses that need two or more interventions | 0.444 (4 of 9: R03, R05, R11, R12) |
| failing responses with at least one supported claim | 0.667 |
| kappa, rater A vs rater B | 0.633 |
| kappa vs adjudicated: rater A / rater B / automatic judge | 0.769 / 0.853 / 0.339 |
| judge miss rate: stale / contradicted / unsupported | 0.75 / 0.50 / 0.00 |

Sweep, claim failure probability 0.2, share of failing responses that need two or more
interventions:

| claims per response | concentration 0.0 | 0.5 | 1.0 |
|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.000 |
| 3 | 0.171 | 0.114 | 0.000 |
| 8 | 0.516 | 0.399 | 0.000 |

## Did the hypothesis hold?

Yes on the hand-written sample, which was written to contain mixed cases. That is not
evidence of how common they are. In the sweep it fails in every one-claim cell and in every
cell where all failures of a response share a cause. The zeros and the growth with length
follow from the generator's assumptions. The useful question for a real system is where its
own length and concentration sit.

## Prompt families

| family | claims | response fail rate | mean claim precision |
|---|---|---|---|
| short | 2 | 0.345 | 0.878 |
| long | 8 | 0.560 | 0.936 |

The long family has the lower claim failure rate (0.10 against 0.20), yet more of its
responses contain some failure, because it makes more claims. This reversal is arithmetic.
If a user acts on single facts, ship long. If one wrong claim spoils the whole document,
ship short.

## Expected answers

- Rater disputes: R05.2 (authority rule), R05.3 and R06.1 (conflict rule), R12.1 (stale is
  not contradicted), R04.1 (truth and citation are different axes). The reasons are in
  `fixtures/labels.json`.
- The judge passes 3 of 4 stale claims. After a wave of outdated facts its dashboard stays
  green. It also rejects two correct paraphrases ("LTA", "CEO"), so its accuracy hides
  errors in both directions.
- R02 and R01 state the same opening hours. R02 is supported and R01 is stale, because the
  as-of dates differ. A label without a date is not a label.
- R06 has an ambiguous claim, so it does not fail and has no precision. Its required
  recall is 0, because no supported claim covers the fact. Sending it to adjudication is
  the right action, not scoring it.
