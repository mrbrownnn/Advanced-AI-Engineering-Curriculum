# LAB A — Canonical Request and Adapter Conformance

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 13.1 and 13.2).

## Situation

Your application talks to target `alpha`. Someone proposes `beta` as a cheaper fallback:
"it is compatible, the smoke test returns 200". The two have different wire formats. You
will write what the application means once, translate it for both, and prove with probes
what each target really does.

Both providers are fakes in `starter/providers.py`. Read that file first: it documents the
wire formats and the scripted model. Results describe these fakes, not any real service.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/harness.py`)

In this order:

1. `build_request` and `required_capabilities`: a typed canonical request with no silent defaults.
2. `AlphaAdapter` and `BetaAdapter`: `compile` and `normalize`.
3. `probe`: one behavioural probe per capability in `contracts.py`.
4. `decide` and `route`: dispatch only if required is a subset of verified.
5. `field_statuses`: the per-field diff read from the bytes that were sent.

## BREAK

The tests inject these faults. Watch each one and write down which check caught it.

- Unknown field in the request; missing `temperature` (a silent default in waiting).
- Quotes, braces, newlines and non-ASCII text in a prompt; reordered turns.
- A target that accepts a parameter and ignores it, one feature at a time.
- A history longer than the target keeps.
- A fallback that answers but does not satisfy the request.

Then add one fault of your own to a copy of `AlphaServer` and see whether your probes notice.

## Run

```bash
cd 13-harness-engineering/labs/lab-a-adapter-conformance
python -m pytest tests -q
python experiments/run_conformance.py     # writes results/<stamp>-conformance/
```

## Coverage of the spec

| §06 item | Here | Left to you on real targets |
|---|---|---|
| Canonical request/response/error; two adapters | built | real SDK payloads |
| Canonical events and streaming | LAB C | real event types |
| Schema dialect/subset probes | strict yes/no only (dialect is LAB B) | probe each keyword you use |
| Capability registry and portability matrix | `probe` output, `run_conformance.py` | refresh on every model revision |
| Cancellation, log probabilities | not covered | probe them |
| Latency and attempt cost | probe call count, local compile time | measured network latency and billing |

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite, including one field
diff for each target.
