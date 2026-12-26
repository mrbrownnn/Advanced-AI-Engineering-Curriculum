# LAB B — Self-Consistency, pass@k, and Correlated Error

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 6.2).

**Artifact reuse:** Lab D imports your `workpath.py`. Keep `total_work` and `makespan` stable.

## The situation

A team samples 15 answers per question and reports "99% pass@15", computed from the average
accuracy. Users see far fewer correct answers. You build the accounting that shows where the
difference comes from: unequal difficulty, repeated wrong answers, or the vote itself.

`fixtures/solver.py` is a synthetic solver. Each item has a fixed set of answer scores, and
a candidate is one draw from them. There are four strata: `easy`; `split` (wrong answers
spread out); `trap` (one wrong answer is more likely than the right one); and `unreachable`
(the right answer never appears).

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_passk.py`. For each stratum,
predict the direction of oracle success and of selected accuracy from k=1 to k=15. Fix
`--lam` (accuracy you give up per extra candidate) and `--tie` now.

## What to build (`starter/`)

1. `passk.py`: the four models of Lesson 6.2 and the same-item correlation. Write the
   derivation and the assumption of each one in your report.
2. `voting.py`: answer normalization, plurality with a declared tie rule, strict majority.
3. `workpath.py`: total work, and the finish time with a limited number of workers.
4. `dependence.py`: the accounting for a candidate table, plus entropy, duplicates,
   correctness correlation, and how often two wrong candidates agree.

`tests/test_dependence.py` must reproduce Worked Example B exactly before you look at any
experiment: 0.40, 0.70, 0.50, 0.75.

Keep two sets apart. pass@k is an average over all size-k subsets of the n candidates. The
oracle-selection gap uses the k candidates that the vote really saw.

## Run

```bash
cd 06-reasoning-test-time-compute/labs/lab-b-self-consistency-passk
python -m pytest tests -q
python experiments/run_passk.py --lam 0.01 --temperature 1.0 --tie wrong
```

The run prints every stratum for independent draws, and only the total for the other
protocols and normalizers. All rows are in `results/<stamp>-passk/result.yaml`.
`net` is selected accuracy minus that of the first candidate, minus the price of the extra
candidates.

## BREAK

1. Three sampling protocols break independence: `greedy`, `shared_seed`, `copy_previous`.
   Compare pass@k with the pooled IID value for each. For `copy_previous`, also compare
   `pass@k` with `oracle` at k=3. Why do they differ, and which one can you still trust?
2. Two careless normalizers are built in: `strip-only` and `digits-only`. Which one splits
   answers and which one merges or corrupts them? What does each do to accuracy?
3. Rerun with `--tie first`. Does your conclusion about k=5 survive?
4. Compare k=15 voting with one `greedy` answer. Explain the result from the way this
   solver works, then say why a real model may behave differently.

## Covered here, and left to you

- Covered: k, temperature, normalizer, tie rule, stratum, all dependent variables of §06,
  the broken-independence run, and the cost-normalized comparison with direct answering.
- Yours, on a real model: artifact 3 with real candidates (seeds, raw text, normalized
  answers, labels), top-p, and prompt variants. Feed rows of the same shape to `evaluate`.

## Submit

`report.md` with the four derivations (sections 1-2 committed first), your `starter/`, and
the `results/` run directories you cite.
