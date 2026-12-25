# LAB B — Position Bias and Swap Estimation

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 39.2).

## The situation

Your UI shows three drafts. Users select the ones they like. Drafts at the top are
looked at more, and your ranker decides what goes on top. So "selected often" mixes
"good" with "shown first". You run a swap intervention to separate the two.

`fixtures/sim.py` is the synthetic product. Read its docstring first. True draft
quality is known to the simulator, so your estimates can be checked. All data are
synthetic.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_swap.py`.

## What to build (`starter/position.py`)

`swap_ratio` (p_k / p_1 with an interval), `raw_ctr`, and `ips_scores` with clipping.

## §06 variables

| §06 item | Where |
|---|---|
| examination curve, swap fraction, sample size | `Config.exam`, `swap_fraction`, `n` |
| clipping threshold | `clip` argument |
| estimated `p_r/p_1`, ranking agreement, variance under clipping | experiment output |

The simulator follows a position-based model unless you set `trust`. Under that model
swapping is correct by design; the experiment checks your code and shows how much data
it needs. Whether real LLM draft or citation lists have position effects is a
hypothesis (CLM-055). Testing it needs a swap on a real product.

## BREAK

1. Flat examination: the ratios must come out as 1 within their intervals.
2. Set rank 3 examination very low. Watch the spread of IPS, then clip and watch the bias.
3. Add `trust` bias (selection that does not depend on quality). Find out what survives.

## Run

```bash
cd 39-feedback-loop-ai-product/labs/lab-b-position-bias-swap
python -m pytest tests -q            # your starter/
python experiments/run_swap.py       # results/<stamp>-swap/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` run you cite.
