"""Lab C: verifiers, correlation and amplification. SIMULATION.

    python experiments/run_cascades.py
"""
import math
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from config import VERIFIERS, Config, Trace  # noqa: E402
from metrics import (amplification, catch_rate, cohen_kappa, implied_rho, mast_code,  # noqa: E402
                     mast_counts, planted_catch_rate, success_rate)
from pipeline import p_eff, p_end, run_task  # noqa: E402

N = 3000
SAS_SUCCESS = 0.6  # declared: one agent doing the whole task in one go; its failure is 1 error


def cell(cfg: Config, **tags) -> dict:
    traces = [run_task(cfg, i) for i in range(N)]
    s = success_rate(traces)
    task_amp, trace_amp = amplification(traces, SAS_SUCCESS, 1 - SAS_SUCCESS)
    row = {**tags, "k": cfg.k, "p": cfg.p, "verifier": cfg.verifier, "rho_same": cfg.rho_same,
           "field_share": cfg.field_share, "spread": cfg.spread, "success": s,
           "se": math.sqrt(s * (1 - s) / N), "mast": mast_counts(traces),
           "amp_task": task_amp, "amp_trace": trace_amp}
    if cfg.verifier == "none":
        row["predicted_independent"] = p_end(cfg.p, cfg.k)
    else:
        v = cfg.field_share if cfg.verifier == "deterministic" else cfg.v
        row["predicted_independent"] = p_end(p_eff(cfg.p, v), cfg.k)
        row["catch_natural"] = catch_rate(traces)
        row["catch_planted"] = planted_catch_rate(cfg, 5000)
        row["implied_rho"] = implied_rho(row["catch_natural"], row["catch_planted"])
    return row


def show(r):
    extra = (f"catch {r['catch_natural']:.3f} planted {r['catch_planted']:.3f} "
             f"rho^ {r['implied_rho']:+.2f}" if "catch_natural" in r else "")
    print(f"  {r['verifier']:18s} success {r['success']:.3f} (indep {r['predicted_independent']:.3f}) "
          f"A_task {r['amp_task']:.2f} A_trace {r['amp_trace']:.2f} {extra}")


def main():
    rows = []
    for k in (3, 6, 10):
        for p in (0.95, 0.85):
            print(f"\nk={k} p={p}")
            for verifier in VERIFIERS:
                rows.append(cell(Config(k=k, p=p, verifier=verifier), sweep="main"))
                show(rows[-1])
    print("\ninjected correlation, k=10 p=0.85, same_context")
    for rho in (0.0, 0.3, 0.6, 0.9):
        rows.append(cell(Config(k=10, p=0.85, verifier="same_context", rho_same=rho), sweep="rho"))
        print(f" rho={rho}")
        show(rows[-1])
    print("\nshare of errors a deterministic check can see, k=10 p=0.85")
    for share in (0.1, 0.25, 0.4, 0.7):
        rows.append(cell(Config(k=10, p=0.85, verifier="deterministic", field_share=share), sweep="field"))
        print(f" field_share={share}")
        show(rows[-1])
    print("\neasy and hard tasks, k=10 p=0.85, same_context")
    for rho in (0.0, 0.05, 0.6):
        for spread in (0.0, 0.9):
            rows.append(cell(Config(k=10, p=0.85, verifier="same_context", rho_same=rho,
                                    spread=spread), sweep="spread"))
            print(f" rho={rho} spread={spread}")
            show(rows[-1])

    cfg = Config(k=10, p=0.85, verifier="same_context", retry_success=0.7)
    failed = [t for t in (run_task(cfg, i) for i in range(N)) if not t.success]
    a = [mast_code(t) for t in failed]
    # A second coder who codes the LAST failing stage instead of the first.
    b = [mast_code(Trace(t.task_id, t.verifier, t.stages[::-1])) for t in failed]
    agreement = {"coder_a": "first failing stage", "coder_b": "last failing stage",
                 "percent": sum(x == y for x, y in zip(a, b)) / len(a), "kappa": cohen_kappa(a, b)}
    print(f"\ncoder agreement: {agreement}")
    rows.append({"sweep": "coders", **agreement})

    path = labkit.write_run(LAB, "cascades", rows, {
        "question": "When does a verifier help, and how far is success from the independence formula?",
        "workload": {"tasks_per_cell": N, "sas_success": SAS_SUCCESS},
        "confidence": {"method": "binomial standard error per cell", "confidence_level": None,
                       "intervals": {}},
        "known_limitations": ["no false rejects", "correlation is injected, not discovered",
                              "planted errors carry no blind spot by assumption"]})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
