# LAB C — Cache Boundary and Quality Debt

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 22.4).

## Situation

Two caches are sold as savings. A prefix cache reuses an exact start of a prompt;
moving one changing field may destroy it. A semantic cache reuses a whole answer
for a similar question, which can be the wrong answer. You will measure both.

Everything is **simulated**: token ids, embeddings, latency and prices are
synthetic. This is not any provider's cache.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_caches.py`. The claim to
test: a dynamic field before the stable prefix collapses exact-cache hits, and
moving it after restores them (**H**, `CLM-025`). Also predict which semantic
threshold you would ship.

## What to build (`starter/`)

- `prefix_cache.py`: exact-prefix cache with minimum length and refreshed TTL,
  plus the break-even arithmetic.
- `accounting.py`: run a semantic cache over traffic; keep hits and misses apart;
  split wrong hits into stale and wrong-intent; gate on the success lower bound.

Provided: `traffic.py` (both traffic generators) and a semantic cache.

## BREAK

`starter/bugged_semantic_cache.py` is a working-looking cache with one real bug.
Its hit rate and cost look good. Find the bug by measuring what it serves, then
fix it in place. `tests/test_break.py` passes once it is gone.

Then break your assumptions:
- prompts shorter than the minimum, and gaps beyond the TTL;
- a dynamic field that changes per minute, hour or day instead of per request;
- more traffic on near-duplicate questions (the shift).

A dynamic-first hit share above .5 falsifies the proposed mechanism until you can
explain it.

## Covered here, and left to you

Covered: prefix layout, TTL and gaps, minimum length, read/write tokens, hit
share, simulated TTFT, semantic threshold, shift and staleness, hit/miss success
intervals, cost per success.

Left to you: cached-token counts and TTFT from a real provider or server, real
embeddings, and graded answers. Do not quote the simulated TTFT as a measurement.

## Run

```bash
cd 22-ai-economics/labs/lab-c-cache-quality-debt
python -m pytest tests -q              # your starter/
python experiments/run_caches.py       # results/<stamp>-caches/{raw.jsonl,result.yaml}
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
