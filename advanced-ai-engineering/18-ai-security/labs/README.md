# Module 18 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing
(implementation selection, result writer, toy sandboxes) lives in `_shared/`.

These labs are defensive. Everything runs offline: a toy assistant, fake tools,
reserved `.example` hosts, and canary strings. No real secrets and no real
targets. The toy "model" is a short Python program, so every rate is a fact about
the toy, not about any language model.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Source–sink threat model](lab-a-source-sink-threat-model/) | CPU | 2.5h | `python -m pytest tests -q`; `python experiments/run_cut_analysis.py` |
| [B — Injection and poisoning mechanics](lab-b-injection-poisoning/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_poisoning.py` |
| [C — Detectors under adaptive attack](lab-c-adaptive-detectors/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_stacks.py` |
| [D — Authority gateway, egress proxy, budget ledger](lab-d-authority-egress-ledger/) (BREAK: `starter/bugged_controller.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_egress.py`, `run_authority.py`, `run_ledger.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`.
