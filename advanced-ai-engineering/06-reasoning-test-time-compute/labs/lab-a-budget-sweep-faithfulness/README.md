# LAB A — Sequential Budget Sweep and Faithfulness Probe

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 6.1 and 6.5).

## The situation

You serve two revisions of a synthetic model, `rev-a` and `rev-b`. Each can answer directly
or write a rationale first. Someone proposes to raise the thinking budget for everyone,
because "more tokens means better reasoning". Someone else wants to show the rationale to
users as the reason for the answer. You test both ideas.

`fixtures/synth_model.py` writes the text. It is a simulation. Do not read its `REVISIONS`
table until your report is written: your measurements should tell you how the revisions
differ.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_sweep.py`. Fix these first:
`--lam` (accuracy you give up per 1000 generated tokens), `--min-effect` (smallest utility
change that matters), and the budget step you expect to lose utility.

## What to build (`starter/`)

Build in this order. The docstrings hold the full contract.

1. `answer_parser.py`: turns text into one canonical number or `None`. A truncated
   rationale has no answer. This contract is part of your experiment.
2. `budget_curve.py`: accuracy, executed cost, utility `U = Q - lam * C`, marginal
   accuracy, per-item transitions, a paired bootstrap interval, and a verdict on one step.
3. `faithfulness.py`: how often the answer follows a planted cue, how often the rationale
   reports it, with the right denominator and a no-cue repeat as control.

The tests use the README's worked numbers: 8 of 50 pairs, and the four-row budget table.

## Run

```bash
cd 06-reasoning-test-time-compute/labs/lab-a-budget-sweep-faithfulness
python -m pytest tests -q                              # your starter/
python experiments/run_sweep.py --lam 0.3 --min-effect 0.02
```

The sweep has three conditions. `direct` gives only an answer. `cot-cap` cuts the text at
the budget. `cot-forced` ignores the model's attempts to stop and keeps a small reserve to
state an answer. Each printed row lists, per budget, accuracy `q`, utility `U` and the
share of unparsed answers `inv`. Results go to `results/<stamp>-sweep/`.

## BREAK

1. Compare `cot-cap` and `cot-forced` at 32 tokens. Is the difference reasoning or parsing?
2. Find a budget step that loses utility. Use the transitions to say whether answers got
   worse, or only more expensive. The two revisions do not agree on this.
3. Change `parse_answer` to fall back to the last number in the text. Which curve moves,
   and would you have noticed without the `inv` column? Change it back afterwards.
4. Run the probe with the wrong denominator (all pairs). What would you have claimed?

## Covered here, and left to you

- Covered: direct versus rationale, token cap, stop rule, stratum, deterministic versus
  sampled decoding, benign versus cued prompts, early truncation, forced continuation, and
  repeated loops. TTFT and latency are a fixed formula in the raw data, not timings.
- Yours, on a real model: raw generations, prompt and model revisions, misleading exemplars,
  a temperature sweep, and measured latency. The analysis code works on real rows with the
  same keys.
- Yours, by reading: the effective stopping-criteria list for one run, attached from the
  Section 09 source trace. State which entries are static reading and which you executed.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite. Results are append-only.
