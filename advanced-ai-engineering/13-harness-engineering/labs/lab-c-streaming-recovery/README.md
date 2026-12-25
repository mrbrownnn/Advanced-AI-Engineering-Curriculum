# LAB C — Streaming and Recovery Chaos

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 13.4 and 13.5).

## Situation

Your harness streams tool calls and retries failures. The network cuts bytes anywhere,
events get lost or repeated, servers hang and rate-limit, and the caller has one deadline.
You must build the parts that keep "partly arrived" from ever becoming "done", and keep
all recovery inside one budget.

`starter/wire.py` is provided: the wire format, the Lesson 13.4 fixture, a scripted
provider with named faults, and a simulated clock. Read it first. No time passes for real.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/stream.py`: `Framer`, `Assembler`, `assemble`.
2. `starter/recovery.py`: `classify`, `decide`, `attempt_timeout`, `Ledger`,
   `layered_dispatches`, `run_with_recovery`.

## BREAK

1. Injected by the tests: missing terminal, lost, duplicated and reordered events,
   disconnect, cancellation race, 429, 503, hang, slow consumer, truncation, refusal,
   invalid schema, semantic failure, nested retries.
2. Planted bug: `starter/bugged_gateway.py` is in front of production traffic. It returns
   sensible outcomes and its attempt records look normal. It breaks one of its promises.
   It uses your `classify`, `decide`, `Ledger` and `stream`, so finish those first. Then find the bug
   by measuring: script faults, record the clock and every attempt, and compare with the
   contract in `run_with_recovery`. Fix it in place. `tests/test_break.py` stays red until
   you do.
3. Write one more fault of your own and say which invariant catches it.

## Run

```bash
cd 13-harness-engineering/labs/lab-c-streaming-recovery
python -m pytest tests -q
python experiments/run_chaos.py     # writes results/<stamp>-chaos/ (a few seconds)
```

The experiment prints the chunk-test report (which families are exhaustive, which sampled,
with seed and count), a fault matrix for your driver and the gateway, and saves a per-event
assembly trace and every attempt tree.

## Coverage of the spec

| §06 item | Here | Left to you |
|---|---|---|
| Chunk and delta boundaries, interleaved calls | covered | real provider event types |
| Fault injection, typed terminal states | scripted faults | faults on a real transport |
| Deadlines, shared budget, no multiplication | simulated clock | real SDK and gateway retry settings |
| Latency and cost amplification | simulated ms and billed tokens | measured latency and pricing |
| Consumer speed / backpressure | a per-chunk delay only | real flow control |
| Parallel choices | tool-call index only | multiple choices per response |

Draw the event state machine yourself and put it in the report.

## Submit

`report.md`, your `starter/` with the repaired gateway, and the `results/` directories you cite.
