# Module 10 Labs

Runnable packages for [README §06](../README.md#06-engineering-labs). Conventions: [LABS.md](../../LABS.md).
Shared plumbing (implementation selection, append-only results) is in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Index visibility and delete convergence](lab-a-index-visibility/) (BREAK: `starter/bugged_cache.py`) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_convergence.py`; `python experiments/run_freshness.py` |
| [B — Query and context phase diagram](lab-b-context-phase-diagram/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_phase.py` |
| [C — Contradiction and citation audit](lab-c-contradiction-citations/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_conflicts.py`; `python experiments/run_citation_audit.py` |
| [D — Matched route comparison](lab-d-route-comparison/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_routes.py` |

Run each command from the lab directory. The labs are independent of each other and of other modules.

**What is simulated.** No lab calls a language model. Labs B and D use a small synthetic reader, whose
behaviour is a list of written assumptions at the top of the fixture file. Results show how a policy
behaves *under those assumptions*. They are not measurements of any model, index or product.
Provided code is in `fixtures/`; you only write `starter/`.
