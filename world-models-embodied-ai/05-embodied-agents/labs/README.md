# World Models Module 05 Labs

Scaffolding for [README §06](../README.md#06-engineering-labs). Shared plumbing
(implementation selection, append-only result writer) lives in `_shared/labkit.py`.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — A multi-rate loop in simulation](lab-a-multi-rate-loop/) (BREAK: `starter/bugged_stream.py`) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_rate_sweep.py`; `python experiments/run_spikes.py` |
| [B — Safety governor under an untrusted policy](lab-b-safety-governor/) | CPU | 1.5h | `python -m pytest tests -q`; `python experiments/run_faults.py`; `python experiments/run_limits.py` |

Run each command from the lab directory. You need Python 3.10+, NumPy, PyYAML and pytest.
The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).

Every number here comes from a small simulator with illustrative latencies and speeds.
None of it is a measurement of a robot, and none of it is a safety certificate.
