# LAB D — Instructor Key

Open only after submitting the lab report. No planted-bug file in this lab.

## Gate results (`run_gate.py`, 12 histories)

| candidate | stranded, all to candidate | v1 on old workers | v1 and v2 on old workers |
|---|---|---|---|
| v3_naive | 12/12 (diverges at event 2) | 6 | 0 |
| fulfil_v2 for all | 6/12 (the v1 runs) | 0 | 0 |
| v3_patched | 0 | 0 | 0 |

Toy replay time grows with event count. The values depend on the machine; do not grade
them. With large runs queued last, the median finishes earlier; the last finish depends
on how the large ones pack.

## Injection results (`run_injection.py`, 100 generic campaigns per cell)

Budget = boundaries of the correct pipeline, same for both. Targeted found D1-D4 at
every window width and D5 never. Generic campaigns that found each defect:

| window (s) | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|
| 0.001 | 37 | 0 | 0 | 100 | 0 |
| 0.05 | 46 | 7 | 4 | 100 | 1 |
| 0.5 | 72 | 38 | 17 | 100 | 7 |
| 5.0 | 100 | 90 | 77 | 100 | 24 |

| defect | seeded mistake | why |
|---|---|---|
| D1 | completion recorded before the effect | lost effect; the window includes the whole remote call |
| D2 | new key per attempt | duplicate only if the crash falls between commit and completion |
| D3 | outbox row marked before publish | lost message in a narrow window |
| D4 | compensation list in memory | any restart after the charge loses it: a very wide window |
| D5 | keys expire and the ledger is not consulted | needs a crash after commit AND an outage longer than retention |

## Verdict on the hypothesis

- At 1 ms windows: **supported** (targeted exposes D2 and D3; generic never did).
- At wider windows: **not supported** for any single defect in every campaign; generic
  finds D1-D4 in a growing share of campaigns, at 5 s often as reliably as targeted.
- The opposite also happens: generic finds D5 sometimes and short-downtime targeted
  injection never does. A boundary list without a downtime dimension has a hole.
- The window widths and the downtime mix are assumptions; the generic results follow
  from them. Measure them in a real system before choosing a strategy.
- Improvement a learner should make: add downtime (and two-crash trials) as a second
  dimension of the targeted plan and rerun.

## Source trace: expected answers

Only these points are supported by README Lesson 14.6 (static reading at the pinned
commit): the workflow `start_activity`/`execute_activity` helpers delegate to the
runtime's `workflow_start_activity`; `Replayer.replay_workflow` and `replay_workflows`
consume histories and surface replay failures including nondeterminism; in
`_workflow_replay_iterator` an eviction hook turns a nondeterminism eviction into a
`NondeterminismError` stored as `replay_failure`, which `replay_workflow` raises by
default. File paths, line numbers, parameter lists and the behaviour of
`replay_workflows` under `raise_on_replay_failure`: verify at the pinned commit.

## Release plan: what a good answer has

Old workers stay for open v1/v2 runs or the patch is used; canary new starts first;
rollback keeps a worker that can replay version-3 histories (old code cannot run them);
retire old code only when no open run and no reset or query need remains.
