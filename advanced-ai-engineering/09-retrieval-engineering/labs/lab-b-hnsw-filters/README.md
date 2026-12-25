# LAB B — HNSW and Filter Phase Diagram

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 9.3). Stands alone.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_phase_map.py`.

## The situation

Your vector index is fast in the benchmark. Then tenants arrive: each query may only see a part
of the articles. Some filters admit half of the corpus, some admit eight articles. Articles are
also deleted, updated, and replicated. Find out where approximate search still pays, and what must
never be traded for speed.

## What to build (`starter/`)

1. `hnsw_search.py`: `search_layer`, the loop of Lesson 9.3, extended with a filter and a visit
   limit. Then `search`, the descent through the layers. First make the README trace pass
   (`tests/test_search.py`); nothing else can work before that.
2. `filtered.py`: exact filtered search, ANN recall, and three policies: filter afterwards
   (`post`), filter inside the walk (`walk`), and walk with an exact fallback (`guarded`).
3. `lifecycle.py`: a replica that applies a write log with tombstones, and an audit that checks
   answers against the truth now.

`_shared/hnswgraph.py` stores and builds the graph. It calls **your** `search_layer` on every insert.

Cost is counted in **distance evaluations** ("work", "visited"). That number is the same on every
machine.

## BREAK

1. The experiment injects rare and correlated filters, delete churn, a lagging replica, and a
   caller with a stale access list. For each: what failed, and which check saw it?
2. Planted bug: `starter/bugged_walk.py` is a complete `search_layer` with one real bug. It never
   returns a forbidden node and looks fine without a filter. Find it by measuring against exact
   search, then fix it in place. `tests/test_break.py` passes once it is gone. It does not
   depend on your own code, so you can do it at any time.

## Run

```bash
cd 09-retrieval-engineering/labs/lab-b-hnsw-filters
python -m pytest tests -q
python experiments/run_phase_map.py    # about 15 s; results/<stamp>-phase-map/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Covered here, and not

- Covered: M, ef, size (500 and 2000), filter share and correlation, deletes and updates, replica
  lag, revoked access; ANN recall, relevant recall, work, fallback, build work, graph bytes.
- Simulated: latency and concurrency (part 3). Work becomes time through an assumed cost.
- Not covered: `ef_construction` is fixed in the script (sweep it yourself), segment merges, and
  real memory. At 2000 vectors an exact scan is cheap, so the point where fallback pays will sit
  elsewhere in a large index. Repeat part 2 on a real engine before you use the map.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` runs you cite.
