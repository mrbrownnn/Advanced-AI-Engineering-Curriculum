# LAB A — Deterministic Loop and Budget Guard

**Hardware**: CPU
**Effort**: 3h (2.5h implementation, 0.5h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 12.1, 12.3, 12.4).

## PREDICT gate

Fill `report.md` §1-2 and commit before you run `experiments/run_stop_policies.py`.
Declare your false-stop tolerance there. The script's default is 5%.

## Situation

An agent proposes actions. Sometimes it repeats itself forever, says "done" when it is
not, or asks for a call that costs more than the rest of the budget. You build the part
that is not allowed to be wrong: the controller around it. A scripted task plays the
agent and its tools, so every run is repeatable.

## What to build (`starter/`, in this order)

1. `ledger.py`: reservations, atomic admission, reconciliation, holds, and the
   remaining-deadline rule. Money is in integer micro-USD.
2. `detector.py`: `action_signature` and `StateDeltaDetector`. Two baselines are given.
3. `loop.py`: your transition table and `run_episode`. `Trajectory.move` is given and
   refuses any transition that is not in your table.

Read the docstring at the top of `fixtures/tasks.py` first: it is the interface between
your controller and a task. `fixtures/example_b.json` is Lesson 12.3 Example B as data.

Useful order of work: `python -m pytest tests/test_ledger.py -q`, then
`test_detector.py`, then `test_loop.py`.

## BREAK

1. The tests inject the §06 list: endless calls, alternating plans, identical actions,
   one expensive step, false `done`, legitimate polling, a cancelled call in flight, and
   inner SDK retries.
2. `starter/bugged_ledger.py` is a complete ledger with one real bug. It keeps
   `C + R <= B` at all times, and C is always the exact sum of the charges. Find the bug
   by logging the ledger while it runs. Fix it in place; `tests/test_break.py` then passes.

## Run

```bash
cd 12-agent-loop-engineering/labs/lab-a-loop-budget-guard
python -m pytest tests -q                      # your starter/
python experiments/run_stop_policies.py        # results/<stamp>-stop-policies/
python experiments/run_stop_policies.py --cap 60   # does the step cap change the answer?
```

The experiment runs seven stop policies on the same 900 scripted episodes: five
solvable kinds and four that never finish. An episode counts as a false stop if the
step-cap baseline solves it and the policy does not.

## Coverage of §06

| §06 item | Here |
|---|---|
| Stop policy, progress signal, polling behaviour, task topology | experiment |
| Budget vector | tests, and `--cap` in the experiment |
| Success, false stops, calls, tokens, time, cost, terminal reason, replay agreement | `raw.jsonl` and `result.yaml` |
| False-stop rate of a real agent | not covered: the lengths of flat stretches in `fixtures/tasks.py` are assumptions. Measure them on your own traces before you choose a window |

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
