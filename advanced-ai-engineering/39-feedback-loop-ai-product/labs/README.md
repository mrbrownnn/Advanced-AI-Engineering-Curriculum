# Module 39 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

All data in these labs are produced by seeded simulators and are **synthetic**.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Feedback ledger and nonresponse correction](lab-a-feedback-ledger-nonresponse/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_nonresponse.py` |
| [B — Position bias and swap estimation](lab-b-position-bias-swap/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_swap.py` |
| [C — Feedback to eval and training data](lab-c-feedback-to-datasets/) (BREAK: `starter/bugged_split.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_datasets.py` |
| [D — A/B test audit toolkit](lab-d-ab-audit-toolkit/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_audit.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`.
The labs do not import each other. The GrowthBook and Langfuse source trace (§09) is a
separate artifact and is not part of these packages.
