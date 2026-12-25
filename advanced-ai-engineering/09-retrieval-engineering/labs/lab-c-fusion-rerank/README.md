# LAB C — Hybrid Fusion and Rerank Depth

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 9.4, 9.5).

**Needs Lab A:** the experiment and `conftest.py` import your `bm25.py`, `dense.py` and
`ir_metrics.py`. The tests of this lab run without them; the experiment does not.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_frontier.py`.

## The situation

BM25 finds codes, the vector branch finds synonyms. Someone proposes "just fuse both and rerank the
top 100". Each step costs time on a shared pool of servers. Show which steps earn their cost.

## What to build (`starter/`)

1. `fusion.py`: collapse passages to articles, weighted reciprocal rank fusion, and the union
   recall that no fusion can exceed.
2. `rerank.py`: MaxSim and pooled scoring, a reranker bounded by its depth, the padded token cost
   of a batch, and the frontier of non-dominated points.

The articles are split into 24-token passages. Both branches return passages; judgments are per
article. That is where split votes come from.

The reranker here is MaxSim over static word vectors. It keeps the mechanism (token-level match,
truncation, cost per candidate) but it is not ColBERT and not a cross-encoder.

## BREAK

There is no planted bug here. Use the experiment to answer:

1. Redundant branches: BM25 with analyzer K plus BM25 with analyzer S. What can fusion gain?
2. Items missing from all branches: how many queries have an empty union, and what can tuning do?
3. Truncation: some articles start with a boilerplate paragraph. Compare `max_len` 16, 32, none.
4. Load: compare the depth that is best on paper with the one that survives the queue.
5. Votes: compare identity before fusion with fusion on raw passage ids.

## Run

```bash
cd 09-retrieval-engineering/labs/lab-c-fusion-rerank
python -m pytest tests -q
python experiments/run_frontier.py     # results/<stamp>-frontier/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Covered here, and not

- Covered: branch pairs, weights, `c`, rerank depth, truncation, scoring model, batch size; union
  recall, duplicate passages, quality by slice, token work, largest batch.
- Simulated: service time, loaded P95 and share within the SLO. The constants are at the top of the
  script. Change them and see which conclusions move.
- Change yourself: the branch depth of 50 in part 1.
- Do on real systems: a real cross-encoder or ColBERT model, GPU memory, and measured batch times.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` runs you cite.
