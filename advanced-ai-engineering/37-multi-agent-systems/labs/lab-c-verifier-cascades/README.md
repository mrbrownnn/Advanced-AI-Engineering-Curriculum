# LAB C — Error Cascades and Verifier Correlation

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 37.4).

## Situation

A pipeline of agents passes each result on as fact. A team adds a critic that uses the same
model and the same prompt as the producer, and expects the failure rate to drop by the
critic's catch rate. You will measure what it really catches.

The stages and verifiers are scripted (`starter/config.py` has the settings).
**Everything is a simulation.** The correlation is a parameter you inject; the lab teaches
how to measure it, not how large it is in real systems.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

1. `pipeline.py`: the formulas, the producer, three verifiers, and one retry.
2. `metrics.py`: catch rate on natural and planted errors, implied correlation, two
   amplification measures, MAST coding, and coder agreement.

## BREAK

1. Set correlation to zero. Your measurements must match `p_eff^k` within sampling error.
   If they do not, the harness is wrong, not the hypothesis.
2. Planted bug: `starter/bugged_pipeline.py` runs, its records look normal, and its per-stage
   catch rate looks right. Get your `produce` and `verify` correct first, because it uses
   them. Then run the zero-correlation check on it, find the cause by measuring, and fix it
   in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Not covered |
|---|---|---|
| k = 3, 6, 10, error rate, four verifier settings, injected correlation | yes | real LLM verifiers |
| Success against prediction, catch rate, correlation, both amplifications | yes | false rejects |
| MAST coding | a rule on two categories | the other twelve modes; a second human coder |
| Failed traces for Lab D | Lab D builds its own trajectories | |

The second coder in the experiment is a second rule. If two people can code, hand them 30
failed traces and use `cohen_kappa` on their labels.

## Run

```bash
cd 37-multi-agent-systems/labs/lab-c-verifier-cascades
python -m pytest tests -q
python experiments/run_cascades.py     # results/<stamp>-cascades/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/` with the repaired runner, and
the `results/` directory you cite.
