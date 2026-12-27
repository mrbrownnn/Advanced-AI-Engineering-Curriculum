# Speech Module 10 Labs

Scaffolding for README §06. The layout and the test rules are those of the core track's
`LABS.md`. Shared plumbing (implementation selection, append-only result writer) lives in
`_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Token contracts, pass counts and context budgets](lab-a-token-contracts/) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_contracts.py`; `python experiments/run_timing.py` |
| [B — Decoding stability: RAS, guards, serving-path parity](lab-b-decoding-stability/) (BREAK: `starter/bugged_engine.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_rules.py`; `python experiments/run_paths.py` |
| [C — Cloning evaluation under prompt control](lab-c-cloning-evaluation/) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_prompt_grid.py` |
| [D — Consent and watermark robustness audit](lab-d-consent-watermark/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_audit.py` |

Run each command from the lab directory. The labs do not depend on each other. They need
`numpy`, `scipy`, `pytest`, `hypothesis` and `pyyaml`.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Everything here is synthetic. There are no recordings and no real voices. A "speaker" is a
set of numbers. No lab runs a TTS checkpoint; each lab README lists the steps that remain
for a real model. Never quote a number from these labs as a result of VALL-E, CosyVoice or
AudioSeal.
