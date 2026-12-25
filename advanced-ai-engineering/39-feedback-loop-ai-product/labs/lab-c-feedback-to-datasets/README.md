# LAB C — Feedback to Eval and Training Data

**Hardware**: CPU
**Effort**: 3.5h (2.5h build, 1h analysis)

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 39.3, 39.4).

## The situation

Your team wants to turn thumbs and regenerates into an evaluation set and a training
set. Feedback is biased, the same prompts come back from many users, and anyone with an
account can vote. You build the pipeline and then attack it.

`fixtures/sim.py` is the synthetic log, raters, attackers and edits. Read its docstring
first. All data are synthetic.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_datasets.py`.

## What to build (`starter/feedback_data.py`)

Wilson intervals, the eval set with provenance, selector precision, prevalence
reweighted to exposures, the vote filter with its manifest, the KTO class-weight range
and per-example loss, and normalized token edit cost. The docstrings are the contract.

`starter/bugged_split.py` is the step that separates training from evaluation. It is
already written. See BREAK.

## §06 variables

| §06 item | Where |
|---|---|
| selector, adjudication budget | `build_eval_set` |
| `lambda_D` | `lambda_d_range`, `kto_loss` |
| filter settings | `filter_votes` arguments (`FILTERS` in the experiment) |
| attacker count and vote rate | `draw(attack=...)` |
| precision, composition, class ratio, poisoned fraction, legitimate loss | experiment output |
| many low-rate accounts (CLM-020) | `attack="sleeper"` |
| edit cost under added content (CLM-051) | `draw_edits(added_share=...)` |

Not included: training a KTO model (optional in §06). You write the data and the loss
only. Real vote logs, real raters and real edits are yours to study on your own product.
Do not attack a system you do not own.

## BREAK

1. Run the burst attack, then the sleeper attack, through the same filter.
2. Planted bug: `bugged_split.py` returns believable counts but breaks its contract.
   Find it by measuring its output, not by guessing. Fix it in place.
   `tests/test_break.py` passes once it is fixed.

## Run

```bash
cd 39-feedback-loop-ai-product/labs/lab-c-feedback-to-datasets
python -m pytest tests -q                # your starter/
python experiments/run_datasets.py       # results/<stamp>-datasets/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` run you cite.
