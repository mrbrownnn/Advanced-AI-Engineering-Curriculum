# LAB A — Equal-Budget Baseline and the Capability Ceiling

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 37.1, 37.2, 37.5).

## Situation

A team wants to replace one agent with several and shows a higher success rate. The new
design also spends four times the tokens. You must find out how much of the gain is the
design and how much is the spend.

The "agents" here are a scripted, seeded solver with explicit token costs
(`starter/world.py`). **Everything is a simulation.** It teaches how to compare fairly. It
does not say which design is better for any real model. Read `world.py` first: every
effect in your results comes from a formula or a parameter you can see there.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. State the
smallest success difference that would change your decision.

## What to build (`starter/`)

1. `arms.py`: the native single agent, the budget-matched single agent, orchestrator-worker,
   and debate. Each docstring is the exact contract.
2. `metrics.py`: success intervals, cost per verified success, critical-path time, and the
   summary that keeps requested and measured tokens apart.

## BREAK

The service can cut long thinking without an error (`Setup.thinking_cap`). The last block
of the experiment gives the single agent the same *requested* budget as the multi-agent
arm, then the same *measured* budget. Explain the two gains.

Then try to break your own conclusion: search `load_penalty` and `handoff_loss` for a chain-task
cell where the multi-agent design beats the matched single agent. Report the range you searched.
Say what would have to be true of a real system for such a cell to matter.

## Coverage of the spec

| §06 item | Here | Not covered |
|---|---|---|
| Four arms, both task types, budgets, native level 0.3-0.8, n = 1, 3, 5 | yes (simulated) | real models and tools |
| Success with intervals, measured tokens and calls, cost, critical path | yes | queueing and rate limits in wall time |
| Silent budget cap | yes | your provider's real usage fields |
| COLAB extension with a small local model | no | optional, on your own |

## Run

```bash
cd 37-multi-agent-systems/labs/lab-a-equal-budget
python -m pytest tests -q
python experiments/run_arms.py      # results/<stamp>-arms/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` directory
you cite.
