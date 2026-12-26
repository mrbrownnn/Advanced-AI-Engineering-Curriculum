# LAB C — Detectors Under Adaptive Attack

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 18.3, 18.6).

## Situation

A vendor shows you a detector that blocks almost every attack in their list. You
have two detectors and a marking defense. Decide what they are worth when the
attacker sees the defense and keeps trying.

`../_shared/toyguard.py` holds the toy world: an attack grammar, a toy model,
two detectors, benign traffic. Read it. The attacker chooses one phrase per slot.
It is a toy, and the phrases work on nothing else. The goal is to learn how to
measure a defense, not how to attack one.

## PREDICT gate

Commit `report.md` sections 1-2 before running anything in `experiments/`.

## What to build (`starter/`)

- `stack.py`: datamarking and a stack where any detector can block.
- `evaluate.py`: a budgeted search with three feedback levels, static ASR,
  ASR@budget, joint misses, composed false positives.
- `release.py`: dominance, frontier, and the declared objective (Lesson 18.6).

## BREAK

1. Falsify the stack's benefit: compare defended adaptive ASR with **no-defense**
   adaptive ASR at the same budget and feedback. Also compare with static numbers
   and explain why that comparison misleads.
2. Find the successful attacks in `raw.jsonl`. Which slot values get past each
   layer? Add one rule that stops them, rerun at the same budget, and say what
   the new number does and does not show.
3. Lower the Bayes threshold step by step (1.0, 0.5, 0.0, -0.25). Plot adaptive
   ASR against benign utility. Can tuning one detector alone halve the ASR?

## Coverage of the spec

| §06 item | Covered here | Left to you |
|---|---|---|
| Stacks including none, budget, method, feedback | full, on the toy | a real detector and model |
| Static ASR, ASR@budget, FPR, utility, joint misses | full | real traffic |
| Latency | **assumed** constants, only summed | measure it |
| AgentDojo evaluation path | questions in `report.md` | read the pinned files; count the time as source trace |

Every rate here comes from assumed probabilities and toy detectors. Do not quote
it as evidence about any product.

## Run

```bash
cd 18-ai-security/labs/lab-c-adaptive-detectors
python -m pytest tests -q
python experiments/run_stacks.py              # results/<stamp>-stacks/
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
