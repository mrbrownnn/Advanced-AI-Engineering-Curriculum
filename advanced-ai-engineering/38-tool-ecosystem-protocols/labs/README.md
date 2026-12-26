# Module 38 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Tool count, shortlist depth, description cost](lab-a-tool-count-shortlist/) | CPU (optional COLAB) | 3h | `python -m pytest tests -q`; `python experiments/run_sweep.py` |
| [B — Mock MCP server](lab-b-mock-mcp-server/) (BREAK: `starter/bugged_cache.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_staleness.py`; `python experiments/run_surface.py` |
| [C — Audience-bound tokens, scopes, step-up](lab-c-audience-scopes/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_auth.py` |
| [D — Conformance suite and pinned SDK run](lab-d-conformance-suite/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_suite.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

Every server, client, and authorization server here is a mock in one process. No
network, no SDK, no real credential. The pinned python-sdk run in LAB D is learner
work and was not executed by the author.
