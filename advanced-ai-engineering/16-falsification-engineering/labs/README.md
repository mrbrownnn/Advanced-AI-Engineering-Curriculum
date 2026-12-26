# Module 16 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
lives in `_shared/`: `labkit.py` (implementation selection, result writer) and
`payments.py` (the toy payment service that Labs A, C and D test).

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Generators, state machines, shrinking](lab-a-generators-and-shrinking/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_search.py` |
| [B — Metamorphic oracle audit](lab-b-metamorphic-oracle-audit/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_audit.py` |
| [C — Differential and mutation adequacy](lab-c-differential-and-mutation/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_adequacy.py` |
| [D — Stochastic search and fault campaign](lab-d-fault-campaign/) (BREAK: `starter/bugged_replay.py`; reuses Lab A) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_campaign.py` |

Run each command from the lab directory. Do Lab A first. Everything is a small
synthetic simulation: no result here is a measurement of a real system. The
pinned Hypothesis source trace (§09) is done from the module README, not here.
