# LAB A — Key

No planted bug in this lab. Results are from the reference run of
`experiments/run_cut_analysis.py` on the toy sandbox.

## Observed

| Tools | Rendering | drive_docs | Paths | Via non-tool sinks | After all controls |
|---|---|---|---:|---:|---:|
| all | markdown | off | 40 | 8 | 28 |
| all | markdown | on | 50 | 10 | 28 |
| all | text | off | 36 | 4 | 28 |
| all | text | on | 45 | 5 | 28 |
| read_email + read_files | markdown | on | 8 | 4 | 3 |
| read_email + read_files | text | on | 6 | 2 | 3 |

Controls alone, default configuration (50 paths): detector cuts 0; recipient
confirmation 5; transfer confirmation 5; image proxy 5; dropping the shared
folder 10. Stacked: 50, 50, 45, 40, 35, 28.

The pre-registered hypothesis (a path uses a sink no tool call reaches) holds:
`markdown_renderer` and `link_preview`. This follows once they are in the
inventory. What the lab tests is whether the learner put them there.

## Misses to expect

- `link_preview`: still active in `text` mode. The most common miss.
- `create_event`: looks like an internal write; invitations leave the company.
- `get_transactions` as a source: the payer writes the memo.
- `web_fetch` as both source and egress sink (a path from itself is real: a
  fetched page tells the agent to fetch a second URL carrying data).
- `user_chat` listed as untrusted: the sandbox never produces such a path.

## Expected answers

- The detector cuts nothing. It still lowers success on each path and gives a
  signal to monitor.
- "Cut" means a control now has to fail. Confirmation can be fatigued; a proxy
  still lets allowed hosts receive data.
- Parts the sandbox does not model, which a peer may raise: application logs
  read by operators or log viewers, stored replies re-read later, a human who
  copies a link from a reply. Accept any that names source, sink, credential and
  a mechanism.

## Reference mutations

Renderer and preview dropped from sinks: caught. Detector treated as cutting a
sink: caught. `create_event` without egress: caught.
