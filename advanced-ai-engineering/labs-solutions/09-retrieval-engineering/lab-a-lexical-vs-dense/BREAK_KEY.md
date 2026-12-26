# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference results (3 corpora x 40 queries per slice, nDCG@10)

| system | identifier | keyword | paraphrase | multilingual | misspelled |
|---|---|---|---|---|---|
| bm25-K | 0.888 | 0.590 | 0.358 | 0.213 | 0.199 |
| bm25-S | 0.694 | 0.590 | 0.362 | 0.213 | 0.199 |
| bm25-S index / K query | 0.110 | 0.590 | 0.362 | 0.213 | 0.199 |
| local-32 | 0.207 | 0.473 | 0.287 | 0.165 | 0.193 |
| local-128 | 0.522 | 0.554 | 0.316 | 0.190 | 0.200 |
| glossary-32 | 0.106 | 0.644 | 0.581 | 0.712 | 0.179 |
| glossary-64 | 0.133 | 0.557 | 0.355 | 0.656 | 0.199 |

## Did the hypothesis hold?

It depends on the encoder.

- **Local encoder: rejected.** BM25 is ahead on every slice (misspelled is a near tie, -0.007). The
  local encoder saw too few articles that mix synonyms, so it did not learn them.
- **Glossary encoder: supported.** Identifier -0.782 against BM25, paraphrase +0.222, multilingual
  +0.499. On paraphrase the union recall is 0.524; 0.251 of the relevant articles come only from
  the dense branch and 0.091 only from BM25.

The second result follows partly from an assumption: that encoder was fitted where synonyms are mixed
half of the time and codes were removed. A report that says "dense wins on synonyms" without that
condition overclaims.

## Expected answers

- Analyzer mismatch: only the identifier slice falls. Other queries hold no `-`, so K and S produce
  the same tokens. The remaining 0.110 comes from the issue word in the query.
- Analyzer S loses 0.19 on identifiers even without a mismatch: `xj` and `200` match many articles.
- Corpus change: `avgdl` goes from 37.3 to 59.2 and 132 of 200 queries reorder their old articles.
  `N`, and `n` for `router` and `reboot`, move as well. No old text changed.
- More dimensions are not simply better: 32 beats 16 and 64 for the glossary encoder. The local
  encoder at 128 begins to act like term matching and recovers part of the identifier slice.
- Typos: the misspelled word is unknown to both branches; only the other word still works. Character
  n-grams would give it a chance, and would also blur codes that share a prefix.
- The RSJ row is nearly equal to Lucene's here because hardly any query term is in more than half of
  the articles. The Lesson 9.1 reversal needs common terms.
- Ranks are deterministic. The wall-time column is not.
