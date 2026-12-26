# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see Lab C).
Reference run: toy model, LoRA r = 8 on all linear layers, delta = 0.10, prices as shipped.

## Freshness: 20 changed facts x 2 held-out phrasings

The base model alone scores 0.000 on the changed facts, so the new codes were not guessable.

| Retrieval | Recall@k | Accuracy |
|---|---:|---:|
| k=1, replace | 0.975 | 0.975 |
| k=1, append | 0.000 | 0.000 |
| k=3, replace | 1.000 | 0.850 |
| k=3, append | 0.975 | 0.375 |

- `append` leaves two documents with the same score. The sort keeps the older one first, so
  k=1 always returns the stale fact. With k=3 both versions reach the reader, which has no
  way to tell which is current. The index write succeeded in both cases.
- k=3 finds more and answers worse. That loss belongs to the reader: the base model reads
  one-document contexts better than three-document ones.

| SFT data | Seed | Changed facts | Unchanged facts | RAG k=1 - SFT, 95% interval |
|---|---:|---:|---:|---|
| 1 phrasing | 0 / 1 / 2 | 0.975 / 1.000 / 0.975 | 0.050 / 0.150 / 0.050 | 0.000 [-0.075, 0.075]; -0.025 [-0.075, 0]; 0.000 [-0.075, 0.075] |
| 2 phrasings | 0 / 1 / 2 | 1.000 / 0.925 / 0.950 | 0.350 / 0.200 / 0.050 | -0.025 [-0.075, 0]; 0.050 [-0.050, 0.175]; 0.025 [-0.075, 0.150] |

**Hypothesis, freshness half: held** in all six runs. The quality part could have failed.
The cost part ($2 against $400) follows from the assumed prices.

Two points that students should reach on their own:

- SFT learned the new facts very well, also from one phrasing. The result does not support
  "fine-tuning cannot teach facts". This toy pretraining taught all four phrasings to mean the
  same question, which makes transfer easy. It says nothing against CLM-014, which concerns
  other models and tasks.
- The same runs destroyed most of the 20 facts that did not change (from 1.000 to between
  0.05 and 0.35). The spec compares accuracy on changed facts only, so the verdict never
  sees this. It is the strongest argument against the adapter here. Training on all 40
  current facts would be the fair next experiment.

## Format: 150 tickets per slice

Assumed monthly cost: prompt $1,200, adapter $400. Break-even at 666,667 requests per month.
These match the worked example, because they use its prices.

| SFT data | Slice | SFT validity, seeds 0 / 1 / 2 | Prompt | Verdict |
|---|---|---|---:|---|
| short only | short | 1.000 / 0.993 / 1.000 | 1.000 | supported |
| short only | with note | 0.000 / 0.000 / 0.000 | 1.000 | falsified |
| half with note | short | 0.985 / 1.000 / 1.000 | 1.000 | supported |
| half with note | with note | 0.993 / 0.987 / 0.993 | 1.000 | supported |

**Hypothesis, format half: depends on the training data.** It held on the slices that the
training data covers and was falsified on the slice that it misses. The prompt works on both
slices because the base model saw the instruction with both kinds of ticket. An adapter
trained on mined failures inherits their coverage.

When every pair agrees, the bootstrap interval has zero width, for example [0, 0]. That is
a limit of the method, not certainty. Module 15 covers exact intervals for that case.

## Expected decision records

- Changed facts: retrieval with k=1 and replacing writes. Falsifier: an upper bound of
  RAG - SFT below -0.10, or an index update dearer than a retrain.
- Record format: adapter only if the training data covers every ticket slice and the volume
  exceeds the break-even; keep the prompt as fallback. At 500,000 requests per month the prompt
  is cheaper ($300) and the claim is falsified on cost.
