# LAB B — Query and Context Phase Diagram

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 10.3; stage attribution from Lessons 10.1 and 10.5).

## Situation

A team added a query rewriter and raised top-k. The average improved, but questions about error codes and
"which plan does *not* ..." got worse. You will separate three things that one average hides: did the query keep
its intent, did the evidence reach the context, and was it used?

## PREDICT gate

Fill in and commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

Read `fixtures/world.py` (corpus, retriever, transformations) and `fixtures/reader.py` first.

1. `query_guard.py`: detect a changed identifier, year or negation, and fall back to the original query.
2. `packing.py`: the Lesson 10.3 packing example as code. Drop ineligible and duplicate chunks, fill the token
   budget, and set the order.
3. `stages.py`: name the earliest stage where the evidence was lost.

## What is assumed and what is measured

- The rewriter is written to be lossy, so *that* it drops error codes is given. *How much* opportunity this costs,
  and in which slices, is measured.
- The reader is synthetic. "Evidence in the middle is used less" is an input of the `ends` profile. The order table
  shows how a conclusion changes with the profile. It is not evidence about any model.

## BREAK

- Sweep the overlap threshold in `experiments/run_phase.py` (0.8 and 1.0 are given). Find a case where
  deduplication removes the evidence it should protect, and explain it from the chunk text.
- Write queries that your guard passes although the intent changed.

## Run

```bash
cd 10-advanced-rag/labs/lab-b-context-phase-diagram
python -m pytest tests -q
python experiments/run_phase.py
```

The experiment prints route by slice, packing, order and loss-stage tables. To test another cell, edit `base`.

## Covered here, and left to you

- **Covered:** query route, depth, order, duplicates, distractors, outdated versions, token budget; intent fidelity,
  evidence opportunity, simulated answer quality, latency and tokens.
- **Not covered:** context compression, contradictory sources (Lab C), citation quality (Lab C), and real cost.
- **Needs a real model:** use and support. To run it, replace `answer_is_correct` with a call to your model at a
  pinned revision, and keep the same cases so that the comparison stays paired.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
