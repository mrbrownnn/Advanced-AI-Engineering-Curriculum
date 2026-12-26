# LAB C — Abstention and Consistency Illusions

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 7.3 and 7.4).

**Artifact reuse:** `experiments/run_routing.py` imports `auroc` and `brier` from your Lab B
`starter/metrics.py`. The tests here do not need Lab B.

## The situation

A question-answering service must decide, for each question, whether to deliver the answer
or send it to a person. Wrong answers are expensive, people are slow, and the queue takes at
most half of the traffic. A popular idea is to ask the model ten times: if the answers
agree, trust them. You will build that check, make it compare meanings instead of strings,
and find out what it still cannot see.

`fixtures/make_generations.py` is a toy sampler with seven kinds of questions, including
stable misconceptions, ambiguous questions, and questions with several right answers. Read
its docstring. The `label` of each question comes from the simulated world, never from the
samples.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_routing.py`. Predict three things:
how much semantic grouping lowers the entropy on `paraphrase` questions, whether the AUROC
*inside* that kind also improves, and the accept rate on `misconception` questions.

## What to build (`starter/`)

- `uncertainty.py`: normalize an answer, cluster samples with an equivalence judge, compute
  the entropy, and audit the judge for split and merge errors.
- `routing.py`: utility at a threshold, the full sweep, and the choice of an operating
  point under a queue limit. The Lesson 7.3 table is a test case.

## MEASURE

`experiments/run_routing.py` compares six signals: likelihood, P(True), and the entropy of
samples under four judges (`surface` string match, `loose` word overlap, `semantic` your
`normalize`, `audited` true meanings). It picks one threshold per signal on a selection
split and reports it on a test split, per question kind. It also sweeps the number of
samples and the sampling temperature.

Note: merging clusters can never raise entropy. So "semantic grouping lowers entropy" is
arithmetic, not a finding. The findings are what happens to ranking, utility and errors.

## BREAK

- List questions with entropy 0 and a wrong answer. Raise the sample count to 20. Does the
  accept rate on misconceptions go down?
- The `loose` judge fixes one kind of question and breaks another. Find both in the table
  and in the audit counts. Would its overall numbers have warned you?
- Set `fallback_success` to 0.5 in the experiment. Which operating point moves, and does
  any signal still beat "always deliver"?
- Change `MIX` (for example, no `misconception`). Which conclusions depend on the mix?

## What this package covers

- Covered: sample count, sampling temperature, equivalence method, threshold, ambiguity,
  fallback success; AUROC, Brier for P(True), coverage and risk, calls per question, false
  accepts and rejects by question kind, escalation load.
- Latency is not simulated. Model calls per question stand in for cost. Sequential and
  parallel sampling differ in latency, so say which one you assume.
- Severity is one harm value for every wrong answer. Extend `COSTS` if yours differ.
- You must do on a real model: sample a pinned model at a fixed decoding setting, build a
  real equivalence judge, audit its clusters by hand, and label answers from outside
  evidence. The size of every effect here depends on the simulated mix.

## Run

```bash
cd 07-model-behavior-uncertainty/labs/lab-c-abstention-consistency
python -m pytest tests -q                     # your starter/
python experiments/run_routing.py             # results/<stamp>-routing/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first) with the routing table, the cluster audit, the
counterexample set, and your chosen operating point with the rejected alternatives; your
`starter/`; and the `results/` run directories you cite. Results are append-only.
