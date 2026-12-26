# LAB D — Offline-to-Loaded Retrieval Release

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 9.6, Incident 09.1).

**Needs Lab A:** `evaluate.py` calls your `ir_metrics.py`. Finish Lab A's metrics first.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_release.py`. Write down which release you
expect to ship, before you see any number.

## The situation

One release is live and three candidates want to replace it:

| release | change |
|---|---|
| `current` | BM25 + vectors, fused, no reranking |
| `deep-rerank` | reranks up to 100 candidates |
| `post-filter` | reranks up to 50; applies the tenant filter only after each branch's top 50 |
| `reindex` | reranks up to 50; filters inside the search; one of three replicas has not yet indexed the newest 60 articles |

The offline evaluation has no tenant filter, uses exact vector search, and sees every article.
Production has filters, lagging replicas, bursts, timeouts and clients that cancel.
`fixtures/releases.json` holds the ranked answers, grades and service cost of every release for 150
queries in both settings. It is synthetic; the costs are assumed. ANN recall in it is measured
against exact filtered search at depth 50.

## What to build (`starter/`)

1. `evaluate.py`: per-query scores, means with reported exclusions, and a paired bootstrap interval.
2. `load_report.py`: tail latency, goodput and delivered quality over **all** offered requests.
3. `gate.py`: a release decision from intervals and limits.

The limits are in `LIMITS` in the experiment. If you want others, change them before the first run.

## BREAK

1. The experiment includes queries without any relevant article, bursts, overload, cancellations, a
   stale replica and a changed traffic mix. For each release, name the first condition that hurts it.
2. Planted bug: `starter/bugged_load_report.py` is a complete report with one real bug. Every count
   is right. Drive it from idle to overload and find the column that does not fit the others. Fix it
   in place; `tests/test_break.py` passes once it is gone.

## Run

```bash
cd 09-retrieval-engineering/labs/lab-d-loaded-release
python -m pytest tests -q
python experiments/run_release.py      # results/<stamp>-release/{raw.jsonl,result.yaml}
```

An infinite percentile means that more requests than the percentile allows got no answer.
Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Covered here, and not

- Covered: release, slice, filter, replica state, offered load, bursts, timeout, traffic mix;
  metrics with intervals, ANN gap, freshness (slice `fresh`), end-to-end tails, failures, goodput.
- Simulated: all latency. The load generator replays fixed service costs through a queue.
- Not covered: caches, per-stage tails, and measured capacity. Those need your own service: run the
  same report code on its request log.

## Submit

`report.md` (§1-2 committed first) with your release decision, your `starter/`, and the runs you cite.
