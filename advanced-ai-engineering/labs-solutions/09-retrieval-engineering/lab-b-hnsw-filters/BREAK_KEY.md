# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_walk.py` stops when the popped candidate is farther than the worst result
(`if W and d > worst`). It does not ask whether the result set is full. Without a filter this is
harmless: every frontier node was also offered to `W`, so while `W` has room nothing on the frontier
can be farther than its worst member. With a filter, rejected nodes sit on the frontier but not in
`W`. After the first few accepted nodes the walk stops, although better or missing results are
still reachable. Fix: `if len(W) == ef and d > worst`.

Measured on the test world (600 vectors, ef=40, random filter):

| filter share | bug: recall / visits | fixed: recall / visits |
|---|---|---|
| 100% | 1.000 / 195 | 1.000 / 195 |
| 50% | 1.000 / 323 | 1.000 / 323 |
| 20% | 1.000 / 495 | 1.000 / 495 |
| 5% | 0.928 / 556 | 1.000 / 600 |
| 2% | 0.932 / 556 | 1.000 / 600 |

Mean recall hides it: most queries are perfect and two of 25 come back almost empty. The bug also
looks like a speed-up. The Lesson 9.3 diagram has the same stop rule without the size check. That is
correct there, because the diagram has no filter.

## Reference results (`run_phase_map.py`)

**The hypothesis held** for the tested range, with one correction: selective filters did not always
cost more. With `guarded`, the *middle* of the range was the most expensive.

- Effort (n=2000, M=4): ANN recall 0.843 / 0.957 / 0.995 / 1.000 at ef 10 / 20 / 40 / 80, work 87 /
  113 / 149 / 203. More ef after that adds only work.
- M 4 -> 16: 94 -> 169 bytes per vector, 202 -> 282 evaluations per insert, recall at ef=10 0.843 -> 0.990.
- Relevant recall of *exact* search is 0.635. With M=8, ef=10 has ANN recall 0.970 and relevant
  recall 0.638, slightly above exact. ANN recall is not relevance.
- Filters (M=8, ef=40), random: `post` recall 0.998 / 0.727 / 0.220 / 0.042 at 50 / 20 / 5 / 1%.
  `walk` stays at 1.0 but needs 285 / 687 / 1633 / 2037 evaluations, more than an exact scan from 20% down.
- `guarded` work: 285 / 796 / 204 / 58 / 8 at 50 / 20 / 5 / 1 / 0.4%. At 20% it walks, fails and scans:
  twice the cost of the 400-evaluation scan. At 0.4% it scans at once and does not count as fallback.
- Correlation: with "near" filters `post` keeps recall 1.0 down to 1%. With "far" filters it is
  already 0.5 at 50%. The filter share alone does not predict loss.
- ACL violations are 0 for every policy.
- Load (simulated): 30% of queries with a 20% filter move P99 at 2500/s from 4.4 ms to 544 ms. Mean
  work rises 1.9 times, enough to push four servers past their capacity.
- Churn: after 750 deletes and inserts 43% of the nodes are tombstones, work 126 -> 175, bytes
  119k -> 209k, recall 1.000 -> 0.998. A rebuild restores work and size. Recall did not collapse here.
- Lag: a stale replica with the current access list served no deleted article, because the list no
  longer holds them. With a cached list, 46 of 60 queries (lag 50) and 55 of 60 (lag 100) returned
  deleted articles, and 47-53 returned revoked ones, even on a converged replica. Replica convergence
  and ACL freshness are two separate conditions.

Limits: at 2000 vectors a scan is cheap, so fallback looks better than it will at scale. One graph seed.
