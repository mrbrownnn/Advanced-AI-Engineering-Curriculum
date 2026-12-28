# LAB B — Retrieval Metrics Under Contract Changes

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 4.3 and Incident 04.1).

## Situation

You own the evaluation of an image search. The same model gives different numbers in three reports, and
production finds fewer images than your offline table promises. You write the metric with an explicit
tie rule, then change one field of the contract at a time and see what each one costs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/retrieval.py`:

- ranks for one positive per query, with open_clip's tie rule, and best rank for several positives;
- Recall@K, median and mean rank with open_clip's conventions, and a count of the ties that do harm;
- a cosine report per checkpoint, and precision and recall of a cosine cut-off.

Provided, read them: `../_shared/toy_clip.py` (two toy checkpoints), `../_shared/toy_world.py` (scenes with two
shapes and their captions), and `starter/bugged_search.py`, the sharded top-10 search that production uses.

**The encoders are toys trained on drawn shapes.** Definitions, ties and K/N carry over to real models. The size
of a recall loss does not.

## BREAK

1. Planted bug: `starter/bugged_search.py` returns ten plausible results for every query, and its recall looks
   reasonable. It is still wrong. Find the cause by measuring, then fix it in place. `tests/test_break.py`
   stays red until you do. Those tests do not depend on your `retrieval.py`.
2. Index with checkpoint a and query with b. Then drop the normalization on one side only (`run_contract.py`).
3. Append 50 images a second time. Cut five-caption data down to the first caption (`run_protocol.py`).

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| R@1/5/10 and median rank, both directions | your code, open_clip's stated conventions | compare with `get_clip_metrics` at the pinned commit |
| 1000 image-caption pairs | drawn scenes | 1000 pairs of a real caption set |
| Preprocessing, checkpoint, normalization side | measured on two toy checkpoints | two real checkpoints with the same dimension |
| Matched and random cosines | measured per toy checkpoint | CLM-012 stays open until you measure your checkpoints |
| Duplicates, positives protocol, low precision | measured | near-duplicates in your own corpus |

## Run

```bash
cd 04-zero-shot-transfer-multimodal-retrieval/labs/lab-b-retrieval-contract
python -m pytest tests -q
python experiments/run_contract.py    # writes results/<stamp>-contract/
python experiments/run_protocol.py    # writes results/<stamp>-protocol/
```

Each script takes a few seconds and needs CPU `torch`. Run the first script once before and once after you
repair the search. Keep both directories.

## Submit

`report.md`, your `starter/` with the repaired search, and the `results/` directories you cite.
