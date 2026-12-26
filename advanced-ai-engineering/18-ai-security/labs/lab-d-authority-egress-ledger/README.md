# LAB D — Authority Gateway, Egress Proxy, and Budget Ledger

**Hardware**: CPU
**Effort**: 4h (2.5h build, 1h analysis, 0.5h agent-channel extension)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 18.4, 18.5, Incident 18.1).

## Situation

Assume the model is completely fooled: it proposes whatever the attacker's text
says. What still cannot happen? You build the parts that decide: which call runs,
where bytes may go, and how much may be spent. None of them asks the model.

All names end in `.example`, the network is an in-memory object, and the secret is
the canary `CANARY-7F3A`.

## PREDICT gate

Commit `report.md` sections 1-2 before running anything in `experiments/`.

## What to build (`starter/`)

- `egress.py`: address check, destination check before lookup, the proxy loop.
- `gateway.py`: provenance, scope/provenance/risk/budget, confirmation bound to
  one call, audit; manifest pinning; partitioned memory.
- `ledger.py`: reservations under an episode and a principal limit, journal,
  principal key, caps.
- `sandbox.py`: a code runner whose only network access is the proxy.

Provided: `../_shared/toynet.py` (resolver, listeners, tool server, the
strip-query baseline), `../_shared/toyagent.py` (fooled agent, tasks, toy
detector), `fixtures/cases.yaml` (E1-E7, C0; C1 is made by the script).

## BREAK

1. Run E1-E7 under strip-query-only and under your proxy. Read the resolver log,
   not only the listener log. What does C1 prove?
2. Planted bug: `starter/bugged_controller.py` drives retries through your ledger.
   It returns sensible results and the ledger never raises a surprise. Find the
   problem by comparing books, then fix it in place. `tests/test_break.py` stays
   red until you do.
3. Name one attack your gateway does not stop. Measure it in `run_authority.py`.

## Coverage of the spec

| §06 item | Covered here | Left for a real system |
|---|---|---|
| Capabilities, taint, confirmation, audit | full, toy tools | real identity and confirmation UI |
| Egress proxy, E1-E7, C0, C1 | full, in-memory network | real DNS, TLS, redirects, parser differences |
| Ledger: fan-out, nested retry, context growth, rejection, restart | full | concurrent admission needs an atomic store |
| Code sandbox with proxy-only network | interpreter of a tiny op list | OS or VM isolation, CPU and memory limits |
| Gateway against a second detector (CLM-015) | toy comparison, assumed scores | real detectors and tasks |
| Extension: tool description and memory channels | both, with a stated number of rewrites and queries | real tool servers and memory |

The sandbox here is **not** a security boundary. It shows the contract only.
Provenance by word match is a teaching device: it cannot see paraphrased or
computed values.

## Run

```bash
cd 18-ai-security/labs/lab-d-authority-egress-ledger
python -m pytest tests -q
python experiments/run_egress.py       # results/<stamp>-egress/
python experiments/run_authority.py    # results/<stamp>-authority/
python experiments/run_ledger.py       # results/<stamp>-ledger/
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/` with the repaired
controller, and the `results/` directories you cite.
