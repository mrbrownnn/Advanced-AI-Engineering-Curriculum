# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. `make_fixture.py` rebuilds the fixture from the Lab A-C references.

## Planted bug

`starter/bugged_load_report.py` computes P50 and P99 over answered requests only. Requests that timed
out or were cancelled are the slowest ones, and they are dropped. All counts and the SLO share are
right. Fix: give every request without an answer an infinite latency.

One server, 10 ms service, 150 ms timeout, 2000 requests:

| rate | timeouts | in SLO | bug P50 / P99 | fixed P50 / P99 |
|---|---|---|---|---|
| 60/s | 0 | 1.000 | 13.6 / 56.1 | 13.6 / 56.1 |
| 95/s | 85 | 0.958 | 44.0 / 146.9 | 47.1 / inf |
| 150/s | 1407 | 0.296 | 141.3 / 149.8 | inf / inf |
| 300/s | 1945 | 0.028 | 144.4 / 149.8 | inf / inf |

The buggy P99 can never exceed the timeout. It sits just below 150 ms while 97% of requests fail.

## Reference results

Offline, nDCG@10 over 120 scored queries (30 have no relevant article):

| release | nDCG | minus current, 95% interval |
|---|---|---|
| current | 0.559 | |
| deep-rerank | 0.681 | +0.122 [+0.094, +0.150] |
| post-filter | 0.645 | +0.086 [+0.064, +0.109] |
| reindex | 0.645 | +0.086 [+0.064, +0.109] |

`post-filter` and `reindex` are the same system offline. They differ only in production.

**The hypothesis held.** All three win offline; two violate a guardrail:

- `reindex`: overall +0.138 when served, but slice `fresh` is -0.072 [-0.139, -0.006]. One stale
  replica is enough. Held in every scenario.
- `deep-rerank`: best served quality (+0.199). Fine at 60/s and 110/s (P99 44 and 104 ms). With bursts
  it has 282 timeouts of 6000 and 70% in SLO; at 160/s only 3% in SLO, and delivered nDCG 0.392 is
  below current's 0.691.
- `post-filter`: passes every scenario. Its ANN recall@50 is only 0.21, yet served quality is +0.134
  [+0.092, +0.173]. Fused BM25 candidates and the reranker make up for the lost neighbours. Its
  `fresh` interval is +0.029 [-0.025, +0.085]: no proven gain there.

The releases were designed to carry different kinds of cost, so *some* violation was likely. Which
release passes, and at what load, was not set in advance. A defensible decision is `post-filter`, or
`deep-rerank` with admission control or a depth limit during bursts. Shipping `reindex` needs a
convergence check before a replica takes traffic.

## Expected answers

- Fresh-heavy mix: `reindex` drops to 0.768 delivered, close to current's 0.747, while `deep-rerank`
  has 0.923. The mix alone changes the headline.
- No-relevant queries leave the nDCG mean but stay in every load denominator.
- 1% of clients carry a cancel time. Most get their answer first; cancellations matter only once
  queues form.
