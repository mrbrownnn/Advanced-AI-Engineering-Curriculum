# LAB D — ColPali Page Retrieval and the Storage Ledger

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 4.6 and 4.7).

## Situation

A page index with one vector per patch finds the right page, but it is too big. Somebody proposes to pool the vectors
by a factor of three and shows an average that barely moves. Somebody else set a cut-off on the raw score. You write
the scorer, the pooler and the ledger, and you look at the slices.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/multivector.py`:

- MaxSim for one pair, and for lists of queries and pages with different lengths;
- length normalization, and removal of stored padding;
- hierarchical pooling by the rule of the pinned library (Lesson 4.7);
- bytes per page, GiB per index, and nDCG@5.

Provided, read it: `../_shared/toy_pages.py` draws pages of invented glyphs and holds a tiny trained late-interaction
encoder. It appends 10 augmentation tokens to a query, like the pinned code, or any other number you ask for.
`encode_pages` returns pages as a batched index build stores them, with zero padding.

**This is a toy.** It has about 42 thousand weights, 32 dimensions and at most 174 vectors per page. Pages are
"sparse" (15% of the cells filled) or "dense" (85%). Nothing here is a measurement of ColPali.

## BREAK

All three are in `run_scores.py`. Predict each one first.

1. Query the page index in the reverse direction: a page looks for its text.
2. One cut-off on the raw score, for queries of 3, 8 and 20 words.
3. Query processing from another library version: 5 augmentation tokens instead of 10, same page index.

This lab has no planted bug; Lab B has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| MaxSim by hand for one pair | your function, on a toy pair | one query and one PDF page at the pinned colpali-engine commit |
| Pool factor, stored padding, nDCG@5 per slice | measured on 300 drawn pages | a few hundred PDF pages, `HierarchicalTokenPooler`, your own slices |
| Augmentation count, direction, cut-offs | measured | print the processed query token ids of both library versions |
| Bytes per page | exact arithmetic, also for the lesson's sizes | index metadata and ids |
| Query and scoring latency | small NumPy and PyTorch code on your CPU | your serving hardware |

## Run

```bash
cd 04-zero-shot-transfer-multimodal-retrieval/labs/lab-d-late-interaction-storage
python -m pytest tests -q
python experiments/run_storage.py    # writes results/<stamp>-storage/
python experiments/run_scores.py     # writes results/<stamp>-scores/
```

Each script takes a few seconds and needs CPU `torch`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
