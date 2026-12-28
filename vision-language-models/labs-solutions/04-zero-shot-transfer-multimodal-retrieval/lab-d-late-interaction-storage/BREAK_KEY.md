# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab. All quality numbers come from a toy
encoder on drawn pages. Bytes are exact arithmetic for fp16; scores were computed in float64.

## Storage against quality (reference run, 300 pages, 600 queries)

| Index | Bytes/page | nDCG@5 sparse | nDCG@5 dense | Change sparse | Change dense |
|---|---|---|---|---|---|
| stored with padding | 11136 | 0.964 | 0.653 | | |
| padding removed | 8776 | 0.964 | 0.653 | 0 | 0 |
| pooled, factor 2 | 4580 | 0.980 | 0.541 | +0.016 [+0.006, +0.028] | -0.112 [-0.140, -0.086] |
| pooled, factor 3 | 3181 | 0.986 | 0.343 | +0.022 [+0.010, +0.037] | -0.310 [-0.355, -0.267] |
| pooled, factor 5 | 2037 | 0.970 | 0.121 | +0.006 [-0.009, +0.024] | -0.532 [-0.577, -0.485] |
| pooled, factor 8 | 1418 | 0.916 | 0.071 | -0.048 [-0.077, -0.021] | -0.582 [-0.629, -0.535] |
| random third kept | 3181 | 0.317 | 0.241 | -0.647 [-0.698, -0.596] | -0.412 [-0.462, -0.358] |

**Hypothesis, pooling part: held.** Factor 3 costs nothing on sparse pages and about half of the quality on dense ones.
Much of this follows from counting. A sparse page has 15% filled cells and keeps a third of its vectors, so every word can
keep its own cluster. A dense page has 85% filled cells, so different words must share a vector. The measured part is
how much shared vectors cost. The sparse gain of 0.02 was not predicted; one possible reason is that merging noisy blank cells
removes accidental matches. That was not tested.

Random dropping keeps the same number of vectors and loses far more on sparse pages, because it drops words and blanks alike.
Pooling works by finding redundancy, not by the count alone.

**Hypothesis, padding part: held for the ranking, not strictly for the scores.** Padding is 21% of the stored vectors.
Removing it changes 36 of 180,000 scores. In exactly 36 cases a query vector has only negative similarities with a page, and then a zero
vector wins the max (Lesson 4.6). nDCG@5 did not move. A learner who claims "identical scores" without counting should lose a point.

Scoring takes about a third of the time at factor 3 (0.34 to 0.12 ms per query for 300 pages, on the author's machine).

## What a raw score means (100 dense pages, 10 augmentation tokens)

| Words | Raw, relevant (5/50/95%) | Raw, other pages | Normalized, relevant | Normalized, other |
|---|---|---|---|---|
| 3 | 8.97 / 9.34 / 9.84 | 8.18 / 8.78 / 9.44 | 0.690 / 0.719 / 0.757 | 0.630 / 0.675 / 0.726 |
| 8 | 12.93 / 13.45 / 13.91 | 10.48 / 11.35 / 12.45 | 0.718 / 0.747 / 0.773 | 0.582 / 0.630 / 0.692 |
| 20 | 22.28 / 23.04 / 23.82 | 15.03 / 17.32 / 19.77 | 0.743 / 0.768 / 0.794 | 0.501 / 0.577 / 0.659 |

An irrelevant page for a 20-word query scores higher than the right page for an 8-word query.

| One cut-off, set on 8 words with 10 tokens | Raw 13.28, precision / recall | Normalized 0.738, precision / recall |
|---|---|---|
| 3 words | 0.000 / 0.000 | 0.051 / 0.260 |
| 8 words | 0.542 / 0.780 | 0.542 / 0.780 |
| 20 words | 0.005 / 1.000 | 0.766 / 0.980 |
| 8 words, 5 tokens | 0.000 / 0.000 | 0.447 / 0.850 |

- The raw cut-off returns nothing for short queries and everything for long ones: symptom 1 of Incident 04.1.
- Normalization repairs long queries and the version change. It does **not** repair 3-word queries: 10 of their 13 vectors are
  augmentation tokens, which match every page about equally well. A rank cut-off per query is safer.
- The cut-off was set and tested on the same 8-word queries, so the 8-word row is optimistic.

## Library versions

| Words | nDCG@5 with 0 / 5 / 10 tokens | Same top page, 5 against 10 | Raw shift, 5 to 10 |
|---|---|---|---|
| 3 | 0.622 / 0.515 / 0.251 | 0.37 | +3.65 |
| 8 | 0.951 / 0.942 / 0.914 | 0.92 | +3.71 |
| 20 | 0.996 / 0.993 / 0.993 | 1.00 | +3.74 |

The raw shift breaks a cut-off at once. Rankings barely move for long queries and change a lot for short ones.
In this toy augmentation *hurts* short queries. The ColPali ablation in Lesson 4.6 reports no significant difference in English.
The toy's augmentation vectors carry little information, so do not carry this result over. The model was trained with 10 tokens.

Only the query side changes here. A real upgrade can also change the page prompt or the image processing, which needs a new index.

## Direction (100 dense pages, 100 texts)

| | Top-1 | nDCG@5 |
|---|---|---|
| text to page | 0.810 | 0.920 |
| page to text, page used as the query | 0.340 | 0.518 |
| page to text, forward score transposed | 0.620 | 0.822 |

With the page as the query, every cell must find a match among the few vectors of a text, and most cells are not about it. Keeping the
trained direction inside the max and sorting the texts by it is better, but still worse than the trained task, because raw
scores are now compared across different queries. All texts here have 8 words; mixed lengths would make it worse.

## Author's choices

The encoder first failed to train with ColPali's pairwise loss from random weights, then learned slowly with an in-batch
cross-entropy. A reading stage was added before retrieval training, as a stand-in for the pretrained model. These changes were made
while looking only at the unpooled nDCG@5. Pooling was first run after the encoder was final. Fill rates were fixed in advance.
