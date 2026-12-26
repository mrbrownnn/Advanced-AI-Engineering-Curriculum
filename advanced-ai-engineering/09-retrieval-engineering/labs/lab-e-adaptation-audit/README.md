# LAB E — Adaptation, Negative Audit, and Held-Out Release

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 9.7).

**Needs Labs A and D:** the experiment uses `bm25.py`, `dense.py` and `ir_metrics.py` from Lab A and
`evaluate.py` from Lab D. The tests of this lab run without them.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_adaptation.py`. The hypothesis is in the
spec. The largest acceptable loss on the general domain is `OOD_MARGIN` in the script (0.05
nDCG@10). If you disagree with it, change it now, not after the run.

## The situation

Your encoder knows one half of the product range. For the other half it has never seen the words.
You have 240 training queries, each with **one** labeled article. Other relevant articles exist but
nobody labeled them. You can train with random negatives, with mined hard negatives, with filtered
or audited ones, or with a teacher's margins. Decide whether to ship an adapted encoder at all.

## What to build (`starter/`)

1. `losses.py`: InfoNCE with its gradient and a mask, Margin-MSE, and the negative-count arithmetic.
2. `negatives.py`: mining, masking duplicates and known positives, teacher filtering, and an audit
   of mined negatives by rank on a small label budget.
3. `holdout.py`: split leakage checks, Hole@k, and judgment expansion for all compared systems.

`_shared/toyadapt.py` holds the world and the trainer. The encoder is a table of word vectors, so
training takes a fraction of a second. The training is real; the encoder is a toy. The **teacher is
simulated**: it reads the hidden grade and adds noise. The audit's "human" labels are also the
hidden grades. A gain here is not evidence for any real model.

Training sees the text of the target articles, but no held-out query. That is transductive corpus
access; say so in your report.

## BREAK

There is no planted bug here. The last part of the experiment injects two faults into the batch of
Lesson 9.7: a duplicate of the positive, and a competitor at 0.6 that is really relevant. Explain
the gradient numbers. Then remove the masking in your copy of the script and compare the arms again.

## Run

```bash
cd 09-retrieval-engineering/labs/lab-e-adaptation-audit
python -m pytest tests -q
python experiments/run_adaptation.py   # results/<stamp>-adaptation/{raw.jsonl,result.yaml}
```

Tune only on the `dev` queries (`ndcg_dev`). The `test` queries are for the final comparison.
Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Covered here, and not

- Covered: negative source and filter, teacher margins, temperature (fault table; change `SCALE` to
  retrain), false-negative rate by rank, exact nDCG and recall with paired intervals, Hole@10,
  original and expanded judgments, general-domain slice, a fixed BM25 candidate pool, and new query
  vectors against old document vectors (`old_doc_vectors`).
- Note: every contrastive arm shares the same number of candidate columns. `margin-mse` uses only
  its own triplets, so it differs from the others in more than the loss.
- Not covered: synthetic query generation and its filter, reranker training, served latency, and a
  repeat with an ANN index. For the last one, put the adapted vectors into your Lab B graph.
- Optional on a GPU: repeat the ablation with a small neural encoder. No notebook is supplied.

## Submit

`report.md` (§1-2 committed first): split and teacher manifest, audit table, ablation, both judgment
pools, and a ship / no-change decision with the rollback pair of encoder and index. Add your
`starter/` and the runs you cite.
