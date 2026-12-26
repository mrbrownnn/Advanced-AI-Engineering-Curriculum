# LAB C — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_holdout.py` screens columns with the labels of all rows and splits
afterwards. The holdout rows have already helped to choose the columns, so columns that fit
their labels by chance are kept. Scaling on all rows is the same mistake in a milder form.
Fix: split first, then fit the constant-column filter, the scaling and the screening on
training rows only.

Mean accuracy over 30 seeds, 100 rows, k = 10:

| data | columns | shipped file | corrected |
|---|---|---|---|
| labels unrelated to X | 800 | 0.780 | 0.493 |
| labels unrelated to X | 50 | 0.657 | 0.502 |
| labels unrelated to X | 10 | 0.493 | 0.490 |
| five weak columns (shift 0.5) | 800 | 0.806 | 0.563 |
| five strong columns (shift 2.0) | 800 | 0.986 | 0.963 |

The signature is that accuracy on random labels rises with the number of columns. At 10
columns nothing is screened out, so the bias is gone. With strong signal the two files nearly
agree, which is why a sanity check on an easy dataset does not reveal the bug.

## Reference results: `run_detectors.py` (3 worlds)

Share of documents flagged by kind. "Score" is the benchmark score after removal. Before
removal it is 0.597; after removing exactly the derived documents it is 0.214.

| matcher | verb. | case | near | para. | transl. | same topic | template | precision | recall | score |
|---|---|---|---|---|---|---|---|---|---|---|
| exact | 1.00 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | 0.20 | 0.522 |
| normalized | 1.00 | 1.00 | 0 | 0 | 0 | 0 | 0 | 1.00 | 0.40 | 0.442 |
| 3-gram 0.5 | 1.00 | 1.00 | 0.58 | 0 | 0 | 0 | 0 | 0.99 | 0.52 | 0.394 |
| 3-gram 0.3 | 1.00 | 1.00 | 1.00 | 0 | 0 | 0 | 1.00 | 0.31 | 0.60 | 0.369 |
| concept 0.9 | 1.00 | 1.00 | 0.97 | 0.44 | 0.22 | 0.02 | 0 | 0.89 | 0.73 | 0.322 |
| concept 0.75 | 1.00 | 1.00 | 1.00 | 0.94 | 0.83 | 0.35 | 0 | 0.41 | 0.96 | 0.301 |
| concept 0.6 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.88 | 0 | 0.22 | 0.99 | 0.246 |

- Exact and normalized matching miss every near copy, paraphrase and translation. This is
  true by definition of the matchers.
- False merges depend on the matcher. Loose 3-gram matching removes every document with the
  shared template. The concept matcher removes same-topic documents instead. Looser 3-gram
  thresholds never reach paraphrase or translation, so they cost precision and gain nothing.
- Concept 0.75 finds nearly all derived documents but keeps a score of 0.301: with a recall
  model, a few missed documents still answer their items.
- The score without contamination (0.214) is within sampling noise of the 0.25 guess rate for
  360 items. Same-topic documents give confident wrong answers.
- Residual share after exact matching: 0.066 true, mean upper bound 0.099 from an audit of
  200. The bound may fall below the truth in up to 5% of audits.
- Deduplicating the 60 minority notices with any 3-gram or MinHash threshold of 0.5 or lower,
  or any concept threshold, keeps about one of them (loss 0.98). 3-gram at 0.8 loses 0.09.
  They describe distinct events, so this is loss, not cleaning. A rule on event id keeps them.

## Reference results: `run_splits.py` (30 seeds)

Deployment accuracy is 0.568 for new entities and 0.681 for returning ones.

| split | estimate | gap, new entities | gap, returning entities |
|---|---|---|---|
| random rows | 0.748 | +0.180 +- 0.006 | +0.067 +- 0.005 |
| by entity | 0.688 | +0.120 +- 0.007 | +0.007 +- 0.009 |
| by time | 0.704 | +0.137 +- 0.006 | +0.024 +- 0.005 |
| entity and time | 0.619 | +0.051 +- 0.012 | -0.062 +- 0.012 |

- For new entities the split by both is closest but still optimistic: the effect of x keeps
  fading after the test window.
- For returning entities the split by both is too pessimistic, and the split by time leaves a
  small gap for the same reason. The split by entity lands near the truth, but for the wrong
  reason: two errors (no entity history, no fading) happen to cancel in this world.
- No split is right in general. It must match the deployment population.

**Hypothesis:** held, with two qualifications. Its first half follows from the definition of
exact matching. Its second half held for loose thresholds, not for every looser detector:
normalized matching doubled recall with no false merge.
