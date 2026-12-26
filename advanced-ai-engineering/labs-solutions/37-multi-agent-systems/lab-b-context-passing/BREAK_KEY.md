# Lab B answer key

No planted bug in this lab. Reference run, 50 seeds, simulation only.

## Observed

Input tokens per task and seeded-fact recall, summary length 300:

| Shape, m | forward_all | full_history | last_message | isolated | summarized |
|---|---:|---:|---:|---:|---:|
| heavy workers, 4 | 69,500 | 114,000 | 25,200 | 15,200 | 11,200 |
| light workers, 4 | 17,000 | 30,000 | 22,000 | 13,200 | 11,200 |
| recall (all shapes) | 1.00 | 1.00 | 0.395 | 0.395 | 0.75 |

Summary length 100 gives recall 0.25.

## Hypothesis, part 1: partly false

- Token ranking holds for heavy workers. For light workers with a 2,000-token task,
  `last_message` (22,000) costs more than `forward_all` (17,000): the supervisor reads the
  state once more per round than a chain does. So `forward_all >= last_message` is false there.
- Recall is not the reverse ranking. `forward_all` ties `full_history`; `last_message` ties
  `isolated`, because the supervisor gets the same returned text in both. The difference is
  what sibling workers see, which this recall measure does not test. The summarized handoff
  is cheapest yet keeps more than `last_message` at length 300.

## Hypothesis, part 2 (conflicts): conditional

- Perfect adherence, 4 writers, default bias 0.6: isolated 1.00, shared log 0, single writer 0.
- Default bias 1.0: isolated also 0. Writers that share the same defaults do not conflict,
  so the hypothesis is falsified for that setting.
- Adherence 0.9, bias 1.0: shared log 0.64 against isolated 0.00. A log that departs from the
  defaults and is followed imperfectly creates conflicts that isolation did not have.

## Break: tool filter

Citations checkable: 1.00 forwarded, 0.00 filtered. The claims stay readable in assistant
messages, so the output still looks sourced.

## By construction

Recall of `last_message` and `isolated` is just `report_prob` (0.4). Recall of the summary is
its length divided by the fact size. Conflict rates follow from bias and adherence. The
token counts are arithmetic on trace sizes; the measurement is where the crossover falls.

## Trace answers supported by the module README (static reading; verify at the pinned commit)

- A second handoff in one turn gets "Multiple handoffs detected, ignoring this one."; only the
  first runs.
- The receiver sees the whole history by default. A per-handoff `input_filter` overrides
  `run_config.handoff_input_filter`. `nest_handoff_history` is an opt-in beta that formats one
  summary message by string formatting.
- `remove_all_tools` drops tool calls and tool outputs.
- `Agent.as_tool` runs a nested run and returns the final output (or a custom extractor's
  result, or a fallback). Its default failure function returns error text to the parent.
- `create_supervisor` wires each worker back to the supervisor. `output_mode` defaults to
  `last_message`; `full_history` appends the whole worker message list.
- Line numbers, anything not listed here: verify at the pinned commit.
