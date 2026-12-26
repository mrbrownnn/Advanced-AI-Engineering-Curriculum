# LAB B — Tool Contract and Observation Chaos

**Hardware**: CPU
**Effort**: 3h (2.5h implementation, 0.5h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 12.2, 12.5).

## PREDICT gate

Fill `report.md` §1-2 and commit before you run `experiments/run_chaos.py`.

## Situation

A tool call can fail before it is sent, after it took effect, or while it looks fine.
You build the gateway between an agent and four tools. It must stop bad calls before
they leave, and it must never turn "I do not know" into "it worked".

## The tools

Turn this table into four `ToolContract` objects in `build_catalog()`.

| Tool | Arguments (all required) | Result fields | Notes |
|---|---|---|---|
| `get_config` | `service`: text, 1-40 characters | `service` str, `timeout_ms` int, `version` int | read-only; timeout 3 s; a result older than 5 s is stale |
| `set_config` | `service` as above; `timeout_ms`: 1000-60000; `base_version`: 1 or more | `version` int | receiver deduplicates by `call_id`; timeout 10 s; needs approval; value limit applies to `timeout_ms`; precondition: `base_version` equals `server.config_version(service)` |
| `add_replicas` | `service` as above; `count`: 1-20 | `added` int | can be undone, but a repeat adds more; timeout 10 s; value limit applies to `count` |
| `send_notification` | `channel`: text, 1-40; `text`: 1-200 characters | `message_id` str | cannot be undone; timeout 5 s; needs approval |

The target object is `service`, or `channel` for notifications. `settle_s` (how long
after the response or timeout an effect may still show up in the read-back) is 2 s for
`set_config` and `add_replicas` and 60 s for `send_notification`.

The docstring at the top of `fixtures/toolserver.py` documents how the server behaves,
including which status codes come before any effect. Treat it as the vendor's manual.

## What to build (`starter/`, in this order)

1. `contracts.py`: the catalog, `validate_args`, `intent_hash`, `authorize`.
2. `envelope.py`: `observe` (what does one outcome prove?), `apply_read_back`,
   `may_retry`, `may_claim_success`.
3. `gateway.py`: `call`, `settle`, `execute`.

## BREAK

The server injects the §06 list: malformed arguments, denial, rate limit, timeouts
before and after the effect, partial, corrupt, truncated and stale results, plus a
receipt for work that was never done. Tests judge you by the server's audit log.

Then break the contract itself. In the experiment, one group of cells commits the effect
300 s after the client gave up, long after the declared `settle_s`. Explain in your report
what your gateway does there, for each effect class, and what would prevent it.

## Run

```bash
cd 12-agent-loop-engineering/labs/lab-b-tool-contract-chaos
python -m pytest tests -q               # your starter/
python experiments/run_chaos.py         # results/<stamp>-chaos/
```

The experiment sends the same matrix (tool x fault x authorization x read-back) through
your gateway and through `fixtures/trusting_gateway.py`. The matrix is a list of cases,
one run each. Do not read its counts as failure rates.

## Coverage of §06

Covered: all independent variables, rejection before dispatch, effect-state
classification, unsafe retries (seen as duplicates), and evidence completeness. Not
covered: real tools. To transfer the result, find out for one tool you use which errors
come before the effect and how long its read-back takes to be complete.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
