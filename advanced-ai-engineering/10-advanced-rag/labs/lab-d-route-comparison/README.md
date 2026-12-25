# LAB D — Matched RAG / Long-Context / Hybrid Routing

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 10.6).

## Situation

One team wants to delete the retriever because the context window is now large. Another wants a router. Both bring
a benchmark, each on different questions. You will build the comparison that can settle it: the same questions,
snapshot and load for every route, all work counted, hard limits first, and utility second.

## PREDICT gate

Fill in and commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

1. `measure.py`: refuse an unmatched comparison; turn records into metrics without dropping failures; SLO-goodput;
   the paired difference between two routes.
2. `decision.py`: constraint checks, utility, route selection, the cost weight at which two routes tie, and the
   hybrid route's `choose` rule.

`fixtures/lesson_routes.json` is the route table of Lesson 10.6. The tests check its arithmetic.

## The simulator

`fixtures/service.py` serves six question slices through a queue. It is a **simulation**: retrieval hit rates, reading
speed, prices and the effect of long inputs are assumptions listed at the top of the file. `closed_book` is a control
that uses no evidence. The last table of the experiment changes the dilution assumption, so you can see
how much of the quality gap comes from it. Do not quote any number as a property of a real model.

## BREAK

- Bursts: at `bursty 5/s`, read the decision line. What should a service do with that answer?
- Router shift: the experiment moves the router's signal without changing any answer. Follow the share sent to long
  context, the cost and the error rate.
- Take the Lesson 10.6 table, drop the constraint check, and select by utility alone. Find weights where the stale
  route wins.

## Run

```bash
cd 10-advanced-rag/labs/lab-d-route-comparison
python -m pytest tests -q
python experiments/run_routes.py
```

## Covered here, and left to you

- **Covered:** route, corpus length, slice, temporal state, router threshold and drift, load, bursts, prefix cache;
  quality, full work, tail latency, cost, staleness, abstention, route error and SLO-goodput.
- **Not covered:** evidence order (Lab B), access violations (the check is tested, but the simulator never produces one),
  and per-stage tails.
- **Needs a real model:** the quality column. Produce `Record` rows from your own runs at a pinned model, prompt and
  snapshot. `measure.py` and `decision.py` then work unchanged.

## Submit

`report.md` with a decision log, your `starter/`, and the `results/` directories you cite.
