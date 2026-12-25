# LAB A — Replayable Release and Layered Gate

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 8.1 and 8.2).

## Situation

A team trains on a dataset called "support-answers, latest". Last month's score
cannot be reproduced. The table it was built from has been edited, the paraphrase
service gives new text on every call, and a customer has asked for deletion. You will
build a release that can be replayed, a gate that can refuse a batch, and a deletion
that really converges.

## PREDICT gate

Fill `report.md` sections 1-2 and commit them before you run anything in
`experiments/`. State which rebuilds in `run_replay.py` will be byte-equal, and which defect you expect to pass all four layers.

## What to build (`starter/`)

Work in this order. The docstrings are the contract.

1. `release.py`, identity: `content_id`, `SnapshotStore.put/get`.
2. `release.py`, build: `build_release`, `replay`. `test_release.py` holds the
   Lesson 8.1 ledger: 5 inputs, 4 released, then a correction (4) and a deletion (2).
3. `release.py`, deletion: `descendants`, `delete`, and `surviving_descendants`, an
   audit that must not reuse `descendants`.
4. `gates.py`: `left_join`, the relational, semantic and policy checks,
   `consumer_canary`, and `decide` for quarantine and overrides. The schema layer and
   the gate runner are given.

`fixtures/world.py` is given: the ledger, an upstream source that can be overwritten, a
paraphraser that never repeats itself, and batches with one planted defect each.

The two experiments then answer: which unpinned input changes the release, in how many
passes does a deletion converge, and which layer catches which defect at what cost in
false fails.

## Covered here, and what is left to you

| §06 item | Where |
|---|---|
| Source version and order, transform environment, mutable source | `run_replay.py` (the environment is reduced to the normalizer version) |
| Unit, encoding, join, missing-ID, eligibility, schema-green semantic defects | `run_gate_matrix.py` |
| Overrides, canary, false pass and false fail | `gates.py`, tests, `run_gate_matrix.py` |
| Deletion convergence | `run_replay.py` |
| Library, parallelism and file-order effects of a real pipeline; replay time at scale | You, on one real release (Lesson 8.1 Guided Practice (b)) |
| Reading the pinned TFDV source | You, from §05 Production Source Trace |

## BREAK

1. Run the gate matrix. Find a defect that no layer flags. Which check would have caught
   it, and what would that check need to know?
2. `starter/bugged_deletion.py` is a deletion planner taken from a working pipeline. It
   gives the right answer on every small example. It has one real bug. Do not start by
   reading it: build lineages of growing size, delete one source, and point your audit
   at the survivors. Then repair the file. `tests/test_break.py` turns green when the
   bug is gone.

## Run

```bash
cd 08-ai-data-engineering/labs/lab-a-replayable-release-gate
python -m pytest tests -q          # your starter/
python experiments/run_replay.py
python experiments/run_gate_matrix.py
```

Each experiment prints a table and writes `results/<stamp>-<name>/raw.jsonl` and
`result.yaml`. Runs are never overwritten. Instructor: prefix with `LAB_IMPL=solution`.

## Submit

`report.md` (sections 1-2 committed before any experiment), your `starter/`, and the
`results/` directories you cite.
