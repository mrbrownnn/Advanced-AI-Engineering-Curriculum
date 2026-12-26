"""Lab C experiment 1: raise the scheduler cap at the Lesson 24.3 inputs. SIMULATED.

Decode only, 8,192 retained tokens on average, more arrivals than the replica can serve.

    python experiments/run_limiters.py
"""
from dataclasses import replace

import sweep as S
from screens import ceilings, limiter
from sweep import W, labkit, observed_limiter, simulate

TPOT_S, OUTPUT = 0.040, 512
rows, summary = [], {}
for candidate, tb in ((W.MHA, 24), (W.GQA, 24), (W.GQA, 12)):
    c = replace(candidate, hbm_bytes_per_s=tb * 1e12)
    predicted = ceilings(c, 8192, TPOT_S, W.SCHEDULER_CAP)
    print(f"{c.name} at {tb} TB/s: ceilings {predicted}, screening limiter {limiter(predicted)}")
    for cap in (16, 64, 96, 112, 120, 128, 144, 160, 192, 256):
        records, tel = simulate(c, W.fixed_stream(30, 140, 0), cap, None, 40.0, 140.0)
        # The queue only grows here, so count requests by when they FINISH.
        done = [r for r in records if 40 <= r.arrival_s + r.ttft_s + (OUTPUT - 1) * r.tpot_s < 140]
        tpot = S.p([r.tpot_s for r in done], 0.95)
        row = {"candidate": c.name, "hbm_TB_s": tb, "scheduler_cap": cap, "running": tel.running,
               "finished_per_s": len(done) / 100, "within_tpot_per_s": sum(r.tpot_s <= TPOT_S for r in done) / 100,
               "p95_tpot_ms": 1e3 * tpot, "observed": observed_limiter(tel, tpot, TPOT_S),
               "screen": limiter({**predicted, "scheduler": cap})}
        rows.append(row)
        print("  ", {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items() if k not in ("candidate", "hbm_TB_s")})
    mine = [r for r in rows if r["candidate"] == c.name and r["hbm_TB_s"] == tb]
    best = max(mine, key=lambda r: r["within_tpot_per_s"])
    summary[f"{c.name}, {tb} TB/s"] = {
        "ceilings": predicted, "screening_limiter": limiter(predicted),
        "observed_at_cap_128": next(r["observed"] for r in mine if r["scheduler_cap"] == 128),
        "best_cap": best["scheduler_cap"], "best_within_tpot_per_s": best["within_tpot_per_s"],
        "largest_running_batch_within_tpot": max((r["running"] for r in mine if r["p95_tpot_ms"] <= 1e3 * TPOT_S), default=0)}
path = labkit.write_run(S.LAB, "limiters", rows, {
    "question": "Which resource limits the replica at 24 and at 12 TB/s, and does goodput pass the bandwidth ceiling?",
    "workload": {"context": 8192, "output": OUTPUT, "tpot_limit_ms": 1e3 * TPOT_S, "seed": 0},
    "aggregated_metrics": summary,
    "known_limitations": ["SIMULATED: the engine uses the same bytes model as the screen",
                          "decode only; the prefill cost is left out on purpose"]})
print(f"wrote {len(rows)} rows to {path}")
