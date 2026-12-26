# LAB C — Verifier-Guided Search Under Adversarial Candidates

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 6.3 and 6.4).

## The situation

A verifier scores reasoning steps and answers. The team wants to search wider, because the
mean verifier score keeps rising with the number of candidates. You build the search, keep a
record of every node, and check the verifier against labels it did not produce.

`fixtures/world.py` is a synthetic world. An item needs four valid thoughts in a row. The
verifier's score depends on whether the state is on track, on noise, and on whether an
invalid thought is *persuasive*. The world counts all executed work in a ledger. It also
holds the ground truth; your search must never read it, and a counter checks that.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_search.py`. Say for which of
the six conditions (`good`, `weak`, `blind`, `adversarial-1`, `adversarial-2`, `ood`) guided
search will beat a plain vote that spends the same work. Write your rollback threshold now.

## What to build (`starter/`)

1. `search.py`: `predicted_calls` first, then `beam_search` and `best_of_n` with full node
   records, abstention below a threshold, and `failure_class`. The ledger must match your
   prediction. README check: k=3, b=2, T=3 gives 15 states and 30 or 20 model calls.
2. `verifier_card.py`: item-level selection accounting, the candidate-level confusion table,
   ranking (AUROC), calibration, and the growth of the score-quality gap with pressure.

Work is counted in thought-units: 1 per generated thought, and `--verifier-cost` per
verifier call. A round is a batch of calls that can run in parallel, so rounds stand in for
the critical path.

## Run

```bash
cd 06-reasoning-test-time-compute/labs/lab-c-verifier-guided-search
python -m pytest tests -q
python experiments/run_search.py --verifier-cost 1.0      # about 10 seconds
```

Read a row like this: `oracle` and `selected` come from the same candidate set, `score` is
the mean verifier score of the returned answers, and `vote(10)` is the unguided baseline
with as many full answers as the same units buy. `diff` is guided minus vote, with a 95%
interval. The `card` line describes the verifier on the best-of-8 candidates.

## BREAK

1. **A service with a fault.** `starter/bugged_best_of_n.py` is a finished best-of-N
   service. It answers every item. Its release note says it "saves most verifier calls at
   the same quality". Compare its ledger, its scores and its accuracy with your own
   `best_of_n` on the same items, from small to large n. Find the fault by measuring, write
   down the evidence, then fix the file in place. `tests/test_break.py` turns green when the
   fault is gone.
2. **Persuasive wrong answers.** From best-of-1 to best-of-16 in `adversarial-2`, follow
   oracle, selected and score. Then look at `persuasive_share_of_them`.
3. **Noise or gaming?** Compare `gap_growth_n1_to_n16` for `blind` and `adversarial-2`. One
   of them has no adversary at all. Which extra evidence separates the two explanations?
4. **Pruned or never proposed?** For the beam rows, use the failure classes to say whether a
   better generator or a better verifier would help more.

## Covered here, and left to you

- Covered: candidate count, breadth, verifier quality, threshold, pruning, an out-of-domain
  condition, persuasion strength, and all dependent variables of §06. Depth is fixed at 4;
  change `DEPTH` in both `world.py` and `search.py` to vary it.
- The verifier's quality is an *input* of this simulation. The lab can show what follows
  from a given quality, not how good a real verifier is.
- Yours, on a real verifier: paraphrases, real persuasive solutions, held-out and later
  data, and the source and revision manifest. `verifier_card.py` works on real scores.

## Submit

`report.md` (sections 1-2 committed first) with the verifier card, failure table and
rollback threshold, your `starter/` with the repaired service, and the `results/` you cite.
