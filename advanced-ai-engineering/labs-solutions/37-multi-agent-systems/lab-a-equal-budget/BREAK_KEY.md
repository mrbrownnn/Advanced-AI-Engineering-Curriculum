# Lab A answer key

No planted bug in this lab. All numbers are from the reference, 400 tasks per cell,
simulation only.

## Break: matching on requested tokens

Three-agent debate at 85,800 tokens, single agent capped at 1,500 thinking tokens per call,
skill calibrated to 0.55 native success.

| Single agent | requested | measured | success | debate minus single |
|---|---:|---:|---:|---:|
| matched on requested | 85,800 | 12,800 | 0.540 | +0.102 |
| matched on measured (7 samples) | 162,600 | 89,600 | 0.670 | -0.028 |

The first comparison gives the single agent 15% of the debate's spend. The whole gain
disappears at measured match. The measured arm overshoots by 4% because each call re-reads
11,300 tokens and the vote needs an odd count; report that. Sampling with `shared_error=0.5`
helps far less than independent samples would.

## Observed, main sweep (no cap)

Budgets 30,000, 60,000 and 150,000. Debate with 3 agents cannot read its input below
about 77,000 tokens and with 5 agents below about 138,000, so those run at 150,000 only.

- Independent tasks, orchestrator, load penalty 0.2: MAS minus matched lies between -0.003 and
  +0.025 and no interval excludes zero.
- Independent tasks, orchestrator with 3 or 5 workers, load penalty 0.8: 0.000 to +0.072.
  The intervals that exclude zero are at native 0.3 and 0.55 and the two smaller budgets.
- Chain tasks: orchestrator with 3 or 5 workers loses to matched in every cell (-0.11 to -0.37).
- Debate with 3 or 5 agents loses to matched on both task types, by up to 0.69: many calls
  re-read a long input and each gets little thinking. One agent of either kind ties.
- Against the native agent, chain-task gains stay positive for one worker; with 5 workers they
  are about zero at level 0.55 and negative at level 0.8.
- Gains over native shrink as the native level rises. Part of this is arithmetic: success
  cannot pass 1. No 45% threshold appears or is built in.

## Hypothesis

Partly held. On independent tasks the orchestrator's gain survives matching only when long
context is expensive (load 0.8). At load 0.2 it vanishes, and debate loses outright, so "the
MAS retains a gain" is false there. On chain tasks the gain over native does not always
disappear (one worker), but every multi-worker orchestrator loses to the matched agent. The
chain falsifier was not triggered.

## By construction, or measured?

By construction: chain losses come from `handoff_loss` (0.10 per boundary); the fresh-context
benefit comes from `load_penalty`; more thinking helps through a fixed formula. Which side
wins is set by these parameters. What the lab does establish is the procedure: match
measured spend, pair on tasks, and report which parameter would reverse the result.

## Expected answers

- The matched arm here thinks longer (no cap) or samples and votes (cap). Either is valid if
  stated; it changes the result.
- Spend explains most of MAS minus native. Fresh context explains the load-0.8 gain (set
  `load_penalty=0` to see it go). Parallel breadth changes wall time only.
