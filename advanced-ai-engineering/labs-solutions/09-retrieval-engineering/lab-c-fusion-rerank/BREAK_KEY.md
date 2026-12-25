# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference results (seed 0, 200 queries, nDCG@10)

| list | all | identifier | paraphrase | multilingual | union recall@50 |
|---|---|---|---|---|---|
| bm25 | 0.412 | 0.791 | 0.367 | 0.179 | 0.565 |
| dense | 0.402 | 0.066 | 0.512 | 0.658 | 0.635 |
| RRF c=60, bm25 + dense | **0.319** | 0.243 | 0.350 | 0.303 | 0.834 |
| RRF c=1, bm25 + dense | 0.436 | 0.504 | 0.436 | 0.487 | 0.834 |
| RRF c=60, bm25-K + bm25-S | 0.409 | 0.785 | 0.367 | 0.179 | 0.568 |

**The hypothesis held only in part.** Complementarity was necessary, but not enough. The union holds 0.834 of
the relevant articles against 0.635 for the better branch, yet RRF with c=60 is worse than either
branch alone. Reason: with depth 50 and c=60 the weakest two-list score is 2/110 = 0.0182, and the
strongest single-list score is 1/61 = 0.0164. Any article that both branches rank somewhere, for
example because it holds one of the two query words, beats the best article of one branch.
Complementary finds are exactly the ones that sit in only one list. With c=1 the top ranks count again
and fusion beats both branches overall (0.436), but it still loses the identifier slice. No single
setting wins every slice.

Do not present this as "c=60 is bad". It is a result for this depth, corpus and judgment set.

## Depth, truncation, load (MaxSim on the c=60 list)

| depth | nDCG@10 | pool recall | service ms (sim) | P95 at 120/s (sim) | in SLO |
|---|---|---|---|---|---|
| 0 | 0.319 | 0.246 | 3.0 | 3.0 | 1.000 |
| 10 | 0.373 | 0.246 | 7.7 | 8.2 | 1.000 |
| 25 | 0.432 | 0.374 | 14.6 | 19.2 | 1.000 |
| 50 | 0.507 | 0.643 | 26.2 | 68.8 | 0.924 |
| 100 | 0.579 | 0.926 | 48.6 | 7118 | 0.003 |

(Pool recall for depth 0 is taken at 10.) Quality rises to depth 100, so there is no saturation in this
range. Depth 100 needs 120 x 0.0486 = 5.8 busy servers and there are four: the queue grows without limit,
and P95 depends on the run length. Under the 60 ms SLO, depth 25 (or 50 with `max_len` 32) is the last safe
choice; depth 50 already misses it for 8% of requests. The Pareto list still contains depth 100, because
domination does not know the SLO.

## Expected answers

- Redundant branches: union 0.568 against 0.565. There is nothing to gain and slightly more work.
- Empty unions: 0 queries for bm25 + dense, 4 for the redundant pair. No weight, `c` or reranker
  recovers those four.
- Truncation at depth 50: `max_len` 16 / 32 / none gives 0.369 / 0.435 / 0.507. Boilerplate and long
  articles lose the matching words.
- Model: pooled scoring gives 0.306, below the unreranked 0.319. More work, worse list.
- Batch size does not change quality. Batch 1 has the fewest tokens (1886) but 50 batch overheads:
  64 ms. Batch 50 is fastest (24.4 ms) with a three times larger peak batch.
- Votes: fusion on raw passage ids gives 0.310 against 0.319; identifiers fall from 0.243 to 0.203.
  BM25's top 50 holds about 8 duplicate passages per query.
- Misspelled queries get worse with depth (0.164 -> 0.129): the reranker has no signal for the typo.
