# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see LAB C).

## Reference results (fake providers)

Capability matrix: `alpha` verifies all eight. `beta` verifies `stop_sequences` (by the
declared emulation) and `system_role` (by prepending to the user turn). It fails
`forced_tool_choice`, `strict_schema`, `usage`, `output_limit`, `context_history`, `seed`.

Probe suite cost: 9 calls per target.

Fault detection on `alpha`, 30 seeds, up to 200 requests each:

| Fault | Probes | Outcome monitor: median request of first visible failure |
|---|---|---|
| ignores_force, ignores_strict, ignores_system, ignores_seed, context_window, no_usage | seen | never (30/30) |
| no_stop | seen | 12 |
| limit_cap | seen | 19 |
| mangles_unicode | **missed** | 8 |

**Hypothesis: held in this simulation**, weakly. "At least one" is a low bar, and the
"never" rows follow from what the monitor checks and from the traffic mix. `mangles_unicode`
is the counter-example: no capability names it, so the probes are blind and ordinary traffic
finds it. A probe suite only covers what someone thought of.

## Expected answers

- `beta` accepts `strict`, `tool_mode` and `seed` and returns 200. Accepting is not enforcing.
- `beta` usage: `total_tokens` is known; the input/output split is `None`, never 0.
- A refusal from `beta` has `text: null`. A normalizer that reads only `text` produces an
  empty success.
- `transfer` on `beta` is rejected: forced_tool_choice, output_limit, usage.
