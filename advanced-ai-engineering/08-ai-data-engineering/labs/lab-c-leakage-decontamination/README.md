# LAB C — Leakage and Decontamination Red Team

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 8.4).

## Situation

A benchmark score has jumped. The data team reports: "we ran exact-match
decontamination, the corpus is clean." You are the red team. You have a corpus in which
every leaked document is known, five matchers to build, and an event log on which the
offline score is higher than production.

## PREDICT gate

Fill `report.md` sections 1-2 and commit them before you run anything in
`experiments/`. Predict which derivative types each matcher will miss, and which split will come closest to deployment accuracy for new entities.

## What to build (`starter/`)

1. `detectors.py`: exact and normalized match, word shingles with Jaccard, MinHash,
   a concept matcher that uses a bilingual word list, `audit` (precision and recall) and
   `residual_upper_bound` for what an audit of unflagged documents can still hide.
2. `splits.py`: transitive clusters, splits by entity, by time or both, and an audit that
   counts what crosses the boundary.

`fixtures/world.py` is given. It plants five derivative types (verbatim, case, near,
paraphrase, translation) and four legitimate types (same topic, shared template,
unrelated, and near-identical minority notices about distinct events). All words are
invented. The "model" is a recall toy that understands paraphrase and translation
perfectly. The concept matcher stands in for an embedding model; its word list has 15%
gaps. None of the scores say how a real model or a real embedding behaves.

`run_detectors.py` compares matchers and thresholds, rescores the benchmark after each
removal, and deduplicates the minority notices with the same matcher. `run_splits.py`
compares four splits with the accuracy measured on later data.

## Covered here, and what is left to you

| §06 item | Where |
|---|---|
| Relation type, detector, threshold | `run_detectors.py` |
| Score change, tail loss, residual uncertainty | `run_detectors.py` (last columns) |
| Split unit and time | `run_splits.py` |
| Fit-before-split | BREAK |
| Accessible corpus scope | You: hide a random half of the corpus from the detector, keep it in the model, and compare |
| A learned embedding matcher and hand-labeled pairs from a real corpus | You |

## BREAK

1. Write one new derivative of a benchmark item that keeps its concepts and passes your
   best matcher at the threshold you would ship. Add it to a copy of the corpus.
2. `starter/bugged_holdout.py` reports holdout accuracy for wide tables. The numbers look
   reasonable and the code runs clean. It has one real bug. Find it by measurement: give
   it data for which you know the right answer in advance, and vary the number of
   columns. Then repair the file. `tests/test_break.py` turns green when the bug is gone.

## Run

```bash
cd 08-ai-data-engineering/labs/lab-c-leakage-decontamination
python -m pytest tests -q          # your starter/
python experiments/run_detectors.py
python experiments/run_splits.py
```

Each experiment prints a table and writes `results/<stamp>-<name>/raw.jsonl` and
`result.yaml`. Runs are never overwritten. Instructor: prefix with `LAB_IMPL=solution`.

## Submit

`report.md` (sections 1-2 committed before any experiment), your `starter/`, and the
`results/` directories you cite.
