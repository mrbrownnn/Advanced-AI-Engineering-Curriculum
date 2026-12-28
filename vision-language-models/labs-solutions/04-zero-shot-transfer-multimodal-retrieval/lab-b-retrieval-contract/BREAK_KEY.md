# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All recall numbers come from toy checkpoints on drawn shapes.

## Planted bug

In `starter/bugged_search.py` the global id is `top + n * len(shard)`. `len(shard)` is the length of the *current*
shard. That is right for every full shard and wrong for a shorter last shard. With N = 1000 and shards of 300, items
900-999 are reported as ids 300-399. The fix stores the start of each shard (`top + start`).

Shortest route: search the corpus with its own vectors. Self-recall is exactly 0.900, and all misses are at
positions 900 and above. With shard size 250 or 1000 the bug disappears, so a small unit test with one shard, or a
corpus that divides evenly, never sees it.

| Text to image, checkpoint a | R@10 |
|---|---|
| from ranks | 0.938 |
| sharded search, bugged | 0.842 |
| sharded search, fixed | 0.938 |

The returned scores are correct, only the ids are wrong. Looking at scores finds nothing.

## Contract breaks (reference run, 1000 pairs, R@1 / R@10)

| Condition | a, i2t | a, t2i | b, i2t | b, t2i |
|---|---|---|---|---|
| contract kept | 0.407 / 0.917 | 0.446 / 0.938 | 0.432 / 0.919 | 0.471 / 0.938 |
| 7 caption wordings, range of R@10 | 0.905-0.917 | 0.928-0.938 | 0.919-0.925 | 0.936-0.943 |
| crop 4 px off centre | 0.035 / 0.199 | 0.059 / 0.291 | 0.049 / 0.239 | 0.073 / 0.319 |
| squash instead of crop | 0.139 / 0.494 | 0.207 / 0.600 | 0.164 / 0.541 | 0.215 / 0.656 |
| no mean/std | 0.002 / 0.013 | 0.037 / 0.180 | 0.001 / 0.016 | 0.030 / 0.180 |
| image vectors not normalized | 0.407 / 0.917 | 0.206 / 0.640 | 0.432 / 0.919 | 0.173 / 0.615 |
| text vectors not normalized | 0.323 / 0.847 | 0.446 / 0.938 | 0.344 / 0.857 | 0.471 / 0.938 |
| texts from the other checkpoint | 0.000 / 0.016 | 0.000 / 0.007 | 0.001 / 0.013 | 0.000 / 0.009 |

**Hypothesis: held here, with one exception that matters.**

- Every transform and checkpoint break costs far more than the caption wording (0.012 or less in R@10).
- A checkpoint mismatch gives R@10 between 0.007 and 0.016, against K/N = 0.010. Dimension and code are the same in both
  checkpoints, so nothing raises an error.
- The exception: missing normalization on the *query* side costs exactly nothing. The length of a query multiplies all
  its scores by one factor. Only an un-normalized *candidate* side changes ranks. A test that looks at one
  direction can miss it. This follows from the definition and holds for every model.

The wording spread is small partly because the full caption already names everything and the wrappers occurred
in training. The crop loss is large because this encoder flattens a 6 x 6 feature map and has no tolerance for shifts.
Do not carry either size over to a real model.

## Cosines

| 5% / 50% / 95% | Matched | Random pair | Centre distance |
|---|---|---|---|
| checkpoint a | 0.634 / 0.795 / 0.882 | -0.114 / 0.225 / 0.566 | 0.369 |
| checkpoint b | 0.638 / 0.795 / 0.877 | -0.097 / 0.226 / 0.539 | 0.362 |

The cut-off that keeps 95% of a's matched pairs keeps 95.4% of b's. **So the lesson's warning that a cosine
cut-off does not transfer did not show here.** The two checkpoints share data recipe, architecture and final
scale; only the seed differs. It needs checkpoints with different recipes. The cut-off is poor on both anyway:
precision is 0.05, because 1000 matched pairs compete with 999,000 others. These numbers do not resolve CLM-012.

## Protocol (checkpoint a)

| Condition | R@1 / R@5 / R@10 | Tied queries |
|---|---|---|
| i2t, 1000 pairs | 0.407 / 0.813 / 0.917 | 169 |
| i2t, 50 pairs appended again | 0.388 / 0.804 / 0.908 | 259 |
| t2i, 1000 pairs | 0.446 / 0.854 / 0.938 | 0 |
| t2i, 50 pairs appended again | 0.425 / 0.842 / 0.932 | 100 |
| t2i, same, copies count as positives | 0.447 / 0.846 / 0.932 | 0 |
| i2t, best of 5 positives, 5000 captions | 0.301 / 0.518 / 0.619 | 200 |
| i2t, first caption only, 1000 captions | 0.255 / 0.562 / 0.716 | 116 |
| t2i, 5000 caption queries | 0.337 / 0.688 / 0.793 | 0 |

- Duplicates: the originals keep R@1 0.46 and the appended copies get exactly 0. The tie rule decides, not the model.
- 169 ties exist before any duplication, because short generated captions repeat. Images carry noise and never repeat.
- Lesson 4.3 calls the five-caption protocol easier for image to text and the truncated set harder. That holds at K = 1 (0.301 against 0.255)
  and **reverses at K = 5 and K = 10**. Five positives help, but the candidate list is also five times longer, and here many
  of the 5000 captions are vague (3227 are distinct). Which effect wins depends on K and on the captions.
- One-caption rows with the full caption (0.407) and with the first free caption (0.255) differ only in the text. Two "one caption" protocols are not the same benchmark either.
- Scores rounded to 0.05 tie 599 queries, yet R@10 falls only from 0.938 to 0.926. Count ties before you trust a difference of one point.

## Author's choices

Image noise was set so that R@1 of the unbroken contract is near 0.4, by looking at the unbroken contract only.
Scores in `run_protocol.py` are rounded to 9 decimals so that equal texts tie on every machine.
Intervals are not reported. For one row with n = 1000 the binomial standard error is at most 0.016.
