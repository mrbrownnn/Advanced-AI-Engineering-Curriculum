# LAB A — Lexical vs Exact Dense Retrieval

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 9.1, 9.2; metric rules from 9.6).

**Artifact reuse:** Labs C, D and E import `bm25.py`, `dense.py` and `ir_metrics.py`. Keep the
names and signatures.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_slices.py`.

## The situation

A support site has 600 short articles. People search by product code, with the author's own
words, with synonyms, in Spanish, and with typos. You must decide whether to use BM25, vector
search, or both. Before anyone tunes an index, you need two exact baselines and per-slice numbers.

## What to build (`starter/`)

1. `ir_metrics.py`: Recall, RR and nDCG for one query, with the module's rules.
2. `bm25.py`: two analyzers, two IDF conventions, and an index that supports add and remove.
   `explain()` shows every factor of a score. Its numbers must match Lesson 9.1.
3. `dense.py`: inner product, cosine and L2 on the vectors as given, and exact search.

You do not build an encoder. `_shared/toyencoder.py` gives you two:
- **local**: fitted on the same 600 articles, where authors rarely mix synonyms;
- **glossary**: fitted on 3000 other articles where synonyms and languages are mixed half of the
  time, without product codes. This is an assumption that stands in for pretraining.

Ask what each one can and cannot know before you predict.

## BREAK

There is no planted bug here. Break the system yourself and record what you see:

1. Analyzer mismatch: index with analyzer S, query with K. The experiment has this row. Explain
   which slice falls and why the others do not move.
2. Corpus change: the last part of the experiment adds 400 long templated notes. No old article
   changes. Use `explain()` on one query to show which factor moved.
3. Typos: print the analyzed tokens. Does either branch have a chance? Propose an analyzer that
   does, and measure what it costs on identifiers.

## Run

```bash
cd 09-retrieval-engineering/labs/lab-a-lexical-vs-dense
python -m pytest tests -q
python experiments/run_slices.py       # results/<stamp>-slices/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Covered here, and not

- Covered: analyzer, IDF convention, encoder, dimension, metric, query slice, corpus change;
  ranks, Recall/RR/nDCG, overlap and opportunity, empty answers, wall time of this Python code.
- Change these yourself in the script: `k1`, `b`, metrics without normalization on other encoders.
- Do on real systems: reproduce one score from a pinned engine (Lesson 9.1 guided practice b),
  and repeat the slice table with a real encoder. The latency column says nothing about either.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` runs you cite.
