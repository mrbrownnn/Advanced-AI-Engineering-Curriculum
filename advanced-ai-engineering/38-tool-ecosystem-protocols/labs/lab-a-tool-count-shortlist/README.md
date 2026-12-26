# LAB A — Tool Count, Shortlist Depth, and Description Cost

**Hardware**: CPU (optional COLAB extension)
**Effort**: 3h (2h implementation and runs, 1h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 38.1 and 38.3).

## The situation

Your assistant loads tools from several servers. Every definition is sent on every
model call. You want to know three things: how much the tool block costs, how often
a shortlist of K tools still contains the right one, and whether a longer
description pays for itself.

## PREDICT gate

Fill `report.md` §1-2 and commit before running anything in `experiments/`.

## What to build (`starter/`)

- `budget.py`: context cost, tool budget, chance level, bits over random, adoption rule.
- `retriever.py`: a BM25 shortlist retriever.
- `evaluate.py`: per-episode rows, the recall / choice / arguments decomposition,
  paired comparison, and the knee.

`fixtures/catalog.py` is given. It builds a `distinct` and a `neardup` catalog of 160
tools, three description variants, paired queries (with irrelevance queries), and a
toy chooser.

## What is measured and what is simulated

| §06 variable or output | Here |
|---|---|
| $N$, $K$, catalog, description variant | covered |
| recall@K | real BM25 runs on **synthetic** text |
| $C_{tools}$ | word/punctuation proxy over name and description only (schemas not counted) |
| choice accuracy, argument validity, end-to-end, BoR of a model | **simulated** by the toy chooser; you must rerun them with a model |
| embedding retriever | not provided; optional |
| steps per episode | not covered; needs a real multi-step task loop ($\Delta n_{steps}=0$ in the script) |

The toy chooser cannot support or reject the knee hypothesis. Only a model can. For
that, use `colab.ipynb` (open-weight model) or plug a hosted API you already use into
the `choose(query, shown_tools)` interface. Record model, revision, and date.

The generator decides which synonyms each description variant contains. So the recall
gain of a rewrite is partly set by construction. Say so in your report.

## BREAK and falsify

1. With a real model: if accuracy is flat over all $N$ in both catalogs, the knee
   hypothesis is falsified for that model.
2. If recall stays flat while end-to-end accuracy falls, the loss is in choice.
3. Recompute the adoption rule from your measured deltas. A rewrite that wins on
   success and loses on the rule is rejected.

## Run

```bash
cd 38-tool-ecosystem-protocols/labs/lab-a-tool-count-shortlist
python -m pytest tests -q
python experiments/run_sweep.py      # results/<stamp>-sweep/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
