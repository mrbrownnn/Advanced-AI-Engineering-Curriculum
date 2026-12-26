# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`checkpoint` saves `upto = len(history.events)`, the length of the history, while the
saved state has folded only `tailer.applied` events (the tailer reads one page per
call). Whenever more than a page arrives between checkpoints, the unread events are
claimed as covered and recovery skips them. With `burst <= page` and no earlier lag it
looks correct, so small tests pass. Recovery still returns a well-formed state.
Fix: `store.save(history, tailer.applied, tailer.state)`.

Instrumentation that finds it: log `(upto, number of events folded into state)` at each
save, or compare `recover(...)` with a full fold after every checkpoint.

## Observed reference results (`run_detection.py`, 10 seeds)

| revision | one_restart | restart_sweep | replay_same | replay_moved |
|---|---|---|---|---|
| refactor_only | 0/10 | 0/10 | no | no |
| wall_clock | 0/10 | 10/10 | no | yes |
| fresh_random | 0/10 | 10/10 | yes | yes |
| live_config | 0/10 | 0/10 | no | yes |
| unsorted_listing | 0/10 | 10/10 | yes | yes |
| direct_read | 2/10 | 10/10 | yes | yes |
| timer_reordered | 0/10 | 0/10 | yes | yes |
| step_appended | 0/10 | 0/10 | yes | yes |

56 crash points on the baseline, 0 stuck runs. Simulated completion time: min 30 s,
median 60 s, max 60 s. These come from the 30 s timer and 30 s visibility timeout.

## Verdict on the hypothesis

Supported on these revisions, with a condition. Of 7 harmful revisions, replay in a
changed environment caught 7, a restart at every boundary caught 4, a single restart
caught 1 (and only on 2 of 10 seeds). But replay in an unchanged environment caught
only 5: it missed `wall_clock` and `live_config`. "Replay tests detect divergence"
is true only if the replay environment differs from the recording one.

- `timer_reordered` and `step_appended` are invisible to restarts because a restart
  runs the new code from the start; only old histories show the old order.
- `replay_same` catches `fresh_random`, `unsorted_listing` and `direct_read` because
  the test world has its own random stream.
- `step_appended` is caught because the corpus holds completed runs. A corpus of only
  half-finished runs could miss it.
- The revisions are hand-written. The counts say nothing about real codebases.

## Expected report answers

- Acknowledgement contract: an append is durable when `append` returns; a crash after
  the commit and before the return leaves a durable event the caller never heard of.
- Outside history: activity-service effects, the clock, config, the queue lease.
- Minimum recovery time is the workflow's own 30 s timer; a crash that loses the lease
  can add up to one visibility timeout.
